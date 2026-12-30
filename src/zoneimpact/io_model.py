"""Module A: input-output (Leontief) multiplier model.

Notation
--------
``A``      n x n technical coefficients; ``A[i, j]`` is the input from sector i
           required per unit of output of sector j.
``h``      household income (labour compensation) per unit of output, by sector.
``c``      household consumption coefficients; ``c[i]`` is spending on sector i
           per unit of household income.
``e``      employment per unit of output, by sector.
``f``      direct final-demand (investment) shock by sector.

Type I (open model):   ``L = (I - A)^-1``,  ``x = L f``.
Type II (closed with respect to households)::

    A* = | A  c |        L* = (I - A*)^-1,   x = L*[:n, :n] f
         | h  0 |
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "IOModel",
    "ImpactResult",
    "InputOutputError",
    "io_from_dict",
    "load_io",
    "parse_shock",
]

_TOL = 1e-9


class InputOutputError(ValueError):
    """Raised when an input-output table or shock is invalid."""


def _vector(raw: Any, sectors: Sequence[str], field: str) -> np.ndarray:
    """Convert a list or a ``{sector: value}`` mapping to a validated vector."""
    n = len(sectors)
    if isinstance(raw, Mapping):
        unknown = sorted(set(raw) - set(sectors))
        if unknown:
            raise InputOutputError(f"{field}: unknown sector(s) {unknown}; known sectors: {list(sectors)}")
        values = [raw.get(s, 0.0) for s in sectors]
    elif isinstance(raw, (list, tuple, np.ndarray)):
        values = list(raw)
        if len(values) != n:
            raise InputOutputError(f"{field}: expected {n} values (one per sector), got {len(values)}")
    else:
        raise InputOutputError(f"{field}: expected a list or an object keyed by sector name")
    for s, v in zip(sectors, values):
        if isinstance(v, bool) or not isinstance(v, (Real, np.number)) or not math.isfinite(v):
            raise InputOutputError(f"{field}: value for sector '{s}' must be a finite number, got {v!r}")
    return np.asarray(values, dtype=float)


@dataclass(frozen=True, eq=False)
class ImpactResult:
    """Direct, indirect and induced impacts of a final-demand shock.

    ``by_sector[measure][component]`` is a length-n array; ``totals`` holds the
    economy-wide sums. Measures: ``output`` and, where the corresponding
    coefficients are supplied, ``employment``, ``income`` and ``value_added``.
    Components: ``direct``, ``indirect``, ``induced`` (zero without a Type II
    closure) and ``total``.
    """

    sectors: tuple[str, ...]
    shock: np.ndarray
    by_sector: dict[str, dict[str, np.ndarray]]
    totals: dict[str, dict[str, float]]
    type2: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "sectors": list(self.sectors),
            "shock": self.shock.tolist(),
            "type2": self.type2,
            "totals": self.totals,
            "by_sector": {
                m: {comp: arr.tolist() for comp, arr in comps.items()} for m, comps in self.by_sector.items()
            },
        }


@dataclass(frozen=True, eq=False)
class IOModel:
    """A validated input-output model."""

    sectors: tuple[str, ...]
    A: np.ndarray
    employment: np.ndarray | None = None
    income: np.ndarray | None = None
    consumption: np.ndarray | None = None
    value_added: np.ndarray | None = None
    name: str = ""
    note: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        sectors = tuple(self.sectors)
        n = len(sectors)
        if n == 0:
            raise InputOutputError("sectors: at least one sector is required")
        if len(set(sectors)) != n or not all(isinstance(s, str) and s for s in sectors):
            raise InputOutputError("sectors: names must be unique non-empty strings")
        try:
            A = np.array(self.A, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputOutputError(f"A: must be a numeric {n} x {n} matrix ({exc})") from exc
        if A.shape != (n, n):
            raise InputOutputError(f"A: expected a {n} x {n} matrix to match {n} sectors, got shape {A.shape}")
        if not np.isfinite(A).all():
            raise InputOutputError("A: all coefficients must be finite numbers")
        if (A < 0).any():
            i, j = np.argwhere(A < 0)[0]
            raise InputOutputError(f"A: negative coefficient at row '{sectors[i]}', column '{sectors[j]}'")
        col_sums = A.sum(axis=0)
        if (col_sums >= 1.0).any():
            j = int(np.argmax(col_sums))
            raise InputOutputError(
                f"A: intermediate input coefficients of sector '{sectors[j]}' sum to {col_sums[j]:.4f} "
                "(column sums must be < 1; check that A holds coefficients per unit of output, "
                "with rows = supplying sector and columns = purchasing sector)"
            )
        object.__setattr__(self, "sectors", sectors)
        object.__setattr__(self, "A", A)

        for field_name in ("employment", "income", "consumption", "value_added"):
            raw = getattr(self, field_name)
            if raw is None:
                continue
            vec = _vector(raw, sectors, f"{field_name}_coefficients")
            if (vec < 0).any():
                raise InputOutputError(f"{field_name}_coefficients: values cannot be negative")
            object.__setattr__(self, field_name, vec)

        if (self.income is None) != (self.consumption is None):
            raise InputOutputError(
                "Type II closure needs both 'income_coefficients' (household row) and "
                "'household_consumption_coefficients' (household column); only one was given"
            )
        if self.income is not None:
            over = col_sums + self.income
            if (over > 1.0 + _TOL).any():
                j = int(np.argmax(over))
                raise InputOutputError(
                    f"income_coefficients: intermediate inputs plus labour income of sector '{sectors[j]}' "
                    f"sum to {over[j]:.4f} per unit of output (must be <= 1)"
                )
            total_c = float(self.consumption.sum())
            if total_c > 1.0 + _TOL:
                raise InputOutputError(
                    f"household_consumption_coefficients: sum to {total_c:.4f}; households cannot spend "
                    "more than one unit on local output per unit of income"
                )
            radius = float(np.abs(np.linalg.eigvals(self._closed_matrix())).max())
            if radius >= 1.0 - 1e-12:
                raise InputOutputError(
                    f"the household-closed coefficient matrix is not productive (spectral radius {radius:.4f} "
                    ">= 1); reduce the income or household consumption coefficients"
                )
        if self.value_added is not None:
            if self.income is not None and (self.value_added + _TOL < self.income).any():
                j = int(np.argmax(self.income - self.value_added))
                raise InputOutputError(
                    f"value_added_coefficients: value added of sector '{sectors[j]}' is smaller than its "
                    "labour income coefficient (labour income is a component of value added)"
                )
            over = col_sums + self.value_added
            if (over > 1.0 + _TOL).any():
                j = int(np.argmax(over))
                raise InputOutputError(
                    f"value_added_coefficients: intermediate inputs plus value added of sector '{sectors[j]}' "
                    f"sum to {over[j]:.4f} per unit of output (must be <= 1)"
                )

    # ------------------------------------------------------------------ matrices
    @property
    def n(self) -> int:
        """Number of sectors."""
        return len(self.sectors)

    @property
    def has_type2(self) -> bool:
        """True when household income and consumption coefficients are available."""
        return self.income is not None and self.consumption is not None

    def _closed_matrix(self) -> np.ndarray:
        n = self.n
        closed = np.zeros((n + 1, n + 1))
        closed[:n, :n] = self.A
        closed[:n, n] = self.consumption
        closed[n, :n] = self.income
        return closed

    def leontief_inverse(self) -> np.ndarray:
        """Type I Leontief inverse ``L = (I - A)^-1`` (n x n)."""
        return np.linalg.inv(np.eye(self.n) - self.A)

    def closed_leontief_inverse(self) -> np.ndarray:
        """Type II inverse ``L* = (I - A*)^-1`` ((n+1) x (n+1), households last)."""
        if not self.has_type2:
            raise InputOutputError(
                "Type II results need 'income_coefficients' and 'household_consumption_coefficients'"
            )
        return np.linalg.inv(np.eye(self.n + 1) - self._closed_matrix())

    # --------------------------------------------------------------- multipliers
    def multipliers(self) -> dict[str, np.ndarray]:
        """Sector multipliers per unit of final demand.

        Keys (each a length-n array, one value per sector receiving the demand):

        ``output_type1`` / ``output_type2``
            Total output across the n industries per unit of final demand
            (column sums of ``L`` and of the industry block of ``L*``).
        ``income_effect_type1`` / ``income_effect_type2``
            Household income generated per unit of final demand, ``h L``.
        ``income_type1`` / ``income_type2``
            Ratio multipliers: income effect divided by the direct income
            coefficient ``h_j`` (``nan`` where ``h_j = 0``).
        ``employment_effect_*`` and ``employment_*``
            The same for employment using ``e``.
        """
        L1 = self.leontief_inverse()
        out: dict[str, np.ndarray] = {"output_type1": L1.sum(axis=0)}
        L2 = None
        if self.has_type2:
            L2 = self.closed_leontief_inverse()[: self.n, : self.n]
            out["output_type2"] = L2.sum(axis=0)
        for label, coef in (("income", self.income), ("employment", self.employment)):
            if coef is None:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                effect1 = coef @ L1
                out[f"{label}_effect_type1"] = effect1
                out[f"{label}_type1"] = np.where(coef > 0, effect1 / coef, np.nan)
                if L2 is not None:
                    effect2 = coef @ L2
                    out[f"{label}_effect_type2"] = effect2
                    out[f"{label}_type2"] = np.where(coef > 0, effect2 / coef, np.nan)
        return out

    # ------------------------------------------------------------------- impacts
    def impacts(self, shock: Any) -> ImpactResult:
        """Total direct / indirect / induced impacts of a final-demand shock.

        ``direct = f``, ``indirect = L f - f``, ``induced = L*[:n,:n] f - L f``
        for output; other measures multiply each output component by the
        relevant per-unit-of-output coefficient.
        """
        f = _vector(shock, self.sectors, "final_demand_shock")
        x1 = self.leontief_inverse() @ f
        x2 = self.closed_leontief_inverse()[: self.n, : self.n] @ f if self.has_type2 else x1
        output = {"direct": f, "indirect": x1 - f, "induced": x2 - x1, "total": x2}
        by_sector: dict[str, dict[str, np.ndarray]] = {"output": output}
        for measure, coef in (
            ("employment", self.employment),
            ("income", self.income),
            ("value_added", self.value_added),
        ):
            if coef is not None:
                by_sector[measure] = {comp: coef * arr for comp, arr in output.items()}
        totals = {m: {comp: float(arr.sum()) for comp, arr in comps.items()} for m, comps in by_sector.items()}
        return ImpactResult(
            sectors=self.sectors, shock=f, by_sector=by_sector, totals=totals, type2=self.has_type2
        )


def parse_shock(raw: Any, sectors: Sequence[str]) -> np.ndarray:
    """Validate a final-demand shock given as a list or ``{sector: value}`` mapping."""
    return _vector(raw, sectors, "final_demand_shock")


_KNOWN_FIELDS = {
    "name", "note", "unit", "sectors", "A", "final_demand_shock", "employment_coefficients",
    "income_coefficients", "household_consumption_coefficients", "value_added_coefficients", "tax_rates",
}


def io_from_dict(data: Mapping[str, Any]) -> tuple[IOModel, np.ndarray | None, dict[str, float] | None]:
    """Build ``(model, shock, tax_rates)`` from a decoded JSON object.

    ``shock`` and ``tax_rates`` are ``None`` when absent from the input.
    """
    if not isinstance(data, Mapping):
        raise InputOutputError("input-output file: expected a JSON object at the top level")
    unknown = sorted(set(data) - _KNOWN_FIELDS)
    if unknown:
        raise InputOutputError(f"unknown field(s) {unknown}; allowed: {sorted(_KNOWN_FIELDS)}")
    for required in ("sectors", "A"):
        if required not in data:
            raise InputOutputError(f"missing required field '{required}'")
    sectors = data["sectors"]
    if not isinstance(sectors, (list, tuple)):
        raise InputOutputError("sectors: expected a list of sector names")
    model = IOModel(
        sectors=tuple(sectors),
        A=data["A"],
        employment=data.get("employment_coefficients"),
        income=data.get("income_coefficients"),
        consumption=data.get("household_consumption_coefficients"),
        value_added=data.get("value_added_coefficients"),
        name=str(data.get("name", "")),
        note=str(data.get("note", "")),
        unit=str(data.get("unit", "")),
    )
    shock = None
    if data.get("final_demand_shock") is not None:
        shock = parse_shock(data["final_demand_shock"], model.sectors)
    tax_rates = None
    if data.get("tax_rates") is not None:
        from .fiscal import validate_tax_rates

        tax_rates = validate_tax_rates(data["tax_rates"])
    return model, shock, tax_rates


def load_io(path: str | Path) -> tuple[IOModel, np.ndarray | None, dict[str, float] | None]:
    """Read an input-output JSON file; see :func:`io_from_dict`."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputOutputError(f"cannot read '{path}': {exc.strerror or exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputOutputError(f"'{path}' is not valid JSON: {exc}") from exc
    return io_from_dict(data)
