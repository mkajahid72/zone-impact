"""Module B: difference-in-differences on a region-year panel.

Model (two-way fixed effects, common treatment date)::

    y_it = alpha_i + gamma_t + beta * (treated_i * post_t) + e_it

estimated by OLS with region and year dummies. Standard errors are
cluster-robust by region::

    V = c (X'X)^-1 [ sum_g X_g' u_g u_g' X_g ] (X'X)^-1
    c = G / (G - 1) * (N - 1) / (N - K)

where ``G`` is the number of regions, ``N`` the number of observations and
``K`` the number of estimated coefficients excluding the region fixed effects
(which are nested within the clusters). Inference uses Student's t with
``G - 1`` degrees of freedom.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ._stats import f_sf, t_ppf, t_sf_two_sided

__all__ = [
    "DiDResult",
    "EventStudyResult",
    "Panel",
    "PanelError",
    "did",
    "event_study",
    "load_panel",
    "ols_cluster",
    "panel_from_records",
]

_TRUE = {"1", "1.0", "true", "t", "yes", "y"}
_FALSE = {"0", "0.0", "false", "f", "no", "n"}


class PanelError(ValueError):
    """Raised when panel data are invalid or unsuitable for the estimator."""


# ------------------------------------------------------------------------- panel
@dataclass(frozen=True, eq=False)
class Panel:
    """A validated region-year panel.

    Attributes are equal-length 1-D arrays with one entry per observation.
    """

    region: np.ndarray  # str
    year: np.ndarray  # int
    y: np.ndarray  # float outcome
    treated: np.ndarray  # 0/1, constant within region
    post: np.ndarray  # 0/1, constant within year
    outcome_label: str = "gdp"

    @property
    def regions(self) -> list[str]:
        """Sorted unique region names."""
        return sorted(set(self.region.tolist()))

    @property
    def years(self) -> list[int]:
        """Sorted unique years."""
        return sorted(set(self.year.tolist()))

    @property
    def first_post_year(self) -> int:
        """First year of the post-treatment period."""
        return int(self.year[self.post == 1].min())

    @property
    def balanced(self) -> bool:
        """True when every region is observed in every year."""
        return len(self.y) == len(self.regions) * len(self.years)


def _flag(value: Any, column: str, where: str) -> int:
    text = str(value).strip().lower()
    if text in _TRUE:
        return 1
    if text in _FALSE:
        return 0
    raise PanelError(f"{where}: column '{column}' must be 0/1 (or true/false), got {value!r}")


def panel_from_records(
    records: Iterable[Mapping[str, Any]],
    outcome: str = "gdp",
    log: bool = False,
    _where: Sequence[str] | None = None,
) -> Panel:
    """Build a :class:`Panel` from an iterable of row mappings.

    Each record needs the keys ``region``, ``year``, ``treated``, ``post`` and
    the outcome column (``gdp`` by default). With ``log=True`` the natural log
    of the outcome is used, so the DiD coefficient is approximately a
    proportional effect.
    """
    regions: list[str] = []
    years: list[int] = []
    values: list[float] = []
    treated: list[int] = []
    post: list[int] = []
    for i, rec in enumerate(records):
        where = _where[i] if _where is not None else f"record {i + 1}"
        for col in ("region", "year", outcome, "treated", "post"):
            if col not in rec or rec[col] is None or str(rec[col]).strip() == "":
                raise PanelError(f"{where}: missing value for column '{col}'")
        region = str(rec["region"]).strip()
        try:
            year_f = float(rec["year"])
            if year_f != int(year_f):
                raise ValueError
            year = int(year_f)
        except (TypeError, ValueError):
            raise PanelError(f"{where}: column 'year' must be an integer, got {rec['year']!r}") from None
        try:
            value = float(rec[outcome])
        except (TypeError, ValueError):
            raise PanelError(f"{where}: column '{outcome}' must be numeric, got {rec[outcome]!r}") from None
        if not math.isfinite(value):
            raise PanelError(f"{where}: column '{outcome}' must be finite, got {rec[outcome]!r}")
        if log:
            if value <= 0:
                raise PanelError(f"{where}: cannot take the log of non-positive {outcome} value {value!r}")
            value = math.log(value)
        regions.append(region)
        years.append(year)
        values.append(value)
        treated.append(_flag(rec["treated"], "treated", where))
        post.append(_flag(rec["post"], "post", where))

    if not regions:
        raise PanelError("the panel contains no observations")
    panel = Panel(
        region=np.array(regions, dtype=object),
        year=np.array(years, dtype=int),
        y=np.array(values, dtype=float),
        treated=np.array(treated, dtype=int),
        post=np.array(post, dtype=int),
        outcome_label=f"log({outcome})" if log else outcome,
    )
    _validate_panel(panel)
    return panel


def _validate_panel(panel: Panel) -> None:
    seen: set[tuple[str, int]] = set()
    treated_by_region: dict[str, int] = {}
    post_by_year: dict[int, int] = {}
    for r, t, d, p in zip(panel.region, panel.year, panel.treated, panel.post):
        if (r, t) in seen:
            raise PanelError(f"duplicate observation for region '{r}' in year {t}")
        seen.add((r, t))
        if treated_by_region.setdefault(r, d) != d:
            raise PanelError(
                f"'treated' must be constant within a region, but region '{r}' has both 0 and 1 "
                "(it marks the treatment GROUP; use 'post' for timing)"
            )
        if post_by_year.setdefault(t, p) != p:
            raise PanelError(
                f"'post' must be the same for all regions in a year, but year {t} has both 0 and 1; "
                "staggered treatment timing is not supported"
            )
    n_treated = sum(treated_by_region.values())
    if n_treated == 0 or n_treated == len(treated_by_region):
        raise PanelError("the panel needs at least one treated and one control region")
    if len(treated_by_region) < 3:
        raise PanelError("at least 3 regions are required for cluster-robust inference")
    pre_years = [t for t, p in post_by_year.items() if p == 0]
    post_years = [t for t, p in post_by_year.items() if p == 1]
    if not pre_years or not post_years:
        raise PanelError("the panel needs at least one pre-treatment and one post-treatment year")
    if max(pre_years) > min(post_years):
        raise PanelError(
            f"'post' must switch on once and stay on: year {max(pre_years)} is marked pre-treatment "
            f"but the earlier year {min(post_years)} is marked post-treatment"
        )
    for label, flag in (("treated", 1), ("control", 0)):
        group = panel.treated == flag
        if not (group & (panel.post == 0)).any() or not (group & (panel.post == 1)).any():
            raise PanelError(f"the {label} group has no observations in the pre- or post-treatment period")


def load_panel(path: str | Path, outcome: str = "gdp", log: bool = False) -> Panel:
    """Read a CSV panel with columns ``region, year, <outcome>, treated, post``.

    Column names are case-insensitive; blank lines and lines starting with
    ``#`` are ignored (useful for notes about the data).
    """
    path = Path(path)
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            numbered = [(no, line) for no, line in enumerate(handle, start=1)
                        if line.strip() and not line.lstrip().startswith("#")]
    except OSError as exc:
        raise PanelError(f"cannot read '{path}': {exc.strerror or exc}") from exc
    if not numbered:
        raise PanelError(f"'{path}' contains no data")
    rows = list(csv.reader(line for _, line in numbered))
    header = [h.strip().lower() for h in rows[0]]
    outcome_key = outcome.strip().lower()
    missing = [c for c in ("region", "year", outcome_key, "treated", "post") if c not in header]
    if missing:
        raise PanelError(f"'{path}': missing required column(s) {missing}; found columns {header}")
    records, where = [], []
    for (line_no, _), row in zip(numbered[1:], rows[1:]):
        if len(row) != len(header):
            raise PanelError(f"'{path}' line {line_no}: expected {len(header)} fields, found {len(row)}")
        records.append(dict(zip(header, row)))
        where.append(f"'{path}' line {line_no}")
    return panel_from_records(records, outcome=outcome_key, log=log, _where=where)


# --------------------------------------------------------------------------- OLS
def ols_cluster(
    X: np.ndarray, y: np.ndarray, clusters: np.ndarray, n_nested: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with a cluster-robust (sandwich) covariance matrix.

    Parameters
    ----------
    X, y:
        Design matrix (N x K_total, full column rank) and outcome (N).
    clusters:
        Integer cluster index ``0..G-1`` per observation.
    n_nested:
        Number of columns that are fixed effects nested within clusters; they
        are excluded from ``K`` in the small-sample correction.

    Returns
    -------
    (beta, cov, residuals)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_obs, k_total = X.shape
    if np.linalg.matrix_rank(X) < k_total:
        raise PanelError(
            "the regression design matrix is rank deficient: the treatment effect cannot be "
            "separated from the region and year fixed effects with these data"
        )
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    n_clusters = int(clusters.max()) + 1
    scores = np.zeros((n_clusters, k_total))
    np.add.at(scores, clusters, X * resid[:, None])
    meat = scores.T @ scores
    k = k_total - n_nested
    if n_clusters < 2 or n_obs <= k:
        raise PanelError("not enough clusters or observations to compute cluster-robust standard errors")
    correction = n_clusters / (n_clusters - 1.0) * (n_obs - 1.0) / (n_obs - k)
    return beta, correction * xtx_inv @ meat @ xtx_inv, resid


def _fixed_effects(panel: Panel) -> tuple[np.ndarray, np.ndarray, int]:
    """Constant + region dummies + year dummies (first level of each dropped)."""
    regions, years = panel.regions, panel.years
    r_index = {r: i for i, r in enumerate(regions)}
    t_index = {t: i for i, t in enumerate(years)}
    n = len(panel.y)
    cluster = np.array([r_index[r] for r in panel.region], dtype=int)
    year_idx = np.array([t_index[int(t)] for t in panel.year], dtype=int)
    region_dummies = np.zeros((n, len(regions)))
    region_dummies[np.arange(n), cluster] = 1.0
    year_dummies = np.zeros((n, len(years)))
    year_dummies[np.arange(n), year_idx] = 1.0
    fe = np.column_stack([np.ones(n), region_dummies[:, 1:], year_dummies[:, 1:]])
    return fe, cluster, len(regions) - 1


def _inference(estimate: float, variance: float, df: int) -> tuple[float, float, float, float, float]:
    se = math.sqrt(max(variance, 0.0))
    if se == 0.0:
        t_stat = math.copysign(math.inf, estimate) if estimate != 0 else float("nan")
        p_value = 0.0 if estimate != 0 else float("nan")
        return se, t_stat, p_value, estimate, estimate
    t_stat = estimate / se
    half = t_ppf(0.975, df) * se
    return se, t_stat, t_sf_two_sided(t_stat, df), estimate - half, estimate + half


# --------------------------------------------------------------------------- DiD
@dataclass(frozen=True)
class DiDResult:
    """Two-way fixed effects difference-in-differences estimate."""

    estimate: float
    std_error: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    df: int
    n_obs: int
    n_regions: int
    n_treated: int
    n_control: int
    n_years: int
    first_post_year: int
    balanced: bool
    outcome_label: str
    #: Group means: keys ``treated_pre``, ``treated_post``, ``control_pre``, ``control_post``.
    means: dict[str, float] = field(default_factory=dict)
    #: (treated_post - treated_pre) - (control_post - control_pre) from raw means.
    simple_did: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def did(panel: Panel) -> DiDResult:
    """Estimate the two-way fixed effects DiD coefficient with clustered SEs."""
    fe, cluster, n_nested = _fixed_effects(panel)
    interaction = (panel.treated * panel.post).astype(float)
    X = np.column_stack([fe, interaction])
    beta, cov, _ = ols_cluster(X, panel.y, cluster, n_nested=n_nested)
    n_regions = len(panel.regions)
    df = n_regions - 1
    se, t_stat, p_value, lo, hi = _inference(float(beta[-1]), float(cov[-1, -1]), df)

    means = {}
    for g_label, g in (("treated", 1), ("control", 0)):
        for p_label, p in (("pre", 0), ("post", 1)):
            means[f"{g_label}_{p_label}"] = float(panel.y[(panel.treated == g) & (panel.post == p)].mean())
    simple = (means["treated_post"] - means["treated_pre"]) - (means["control_post"] - means["control_pre"])
    n_treated = len({r for r, d in zip(panel.region, panel.treated) if d == 1})
    return DiDResult(
        estimate=float(beta[-1]),
        std_error=se,
        t_stat=t_stat,
        p_value=p_value,
        ci_low=lo,
        ci_high=hi,
        df=df,
        n_obs=len(panel.y),
        n_regions=n_regions,
        n_treated=n_treated,
        n_control=n_regions - n_treated,
        n_years=len(panel.years),
        first_post_year=panel.first_post_year,
        balanced=panel.balanced,
        outcome_label=panel.outcome_label,
        means=means,
        simple_did=simple,
    )


# ------------------------------------------------------------------- event study
@dataclass(frozen=True)
class EventStudyResult:
    """Year-by-year treated-vs-control differences relative to a reference year.

    ``rows`` holds one dict per year with keys ``year``, ``event_time``
    (``year - first_post_year``), ``estimate``, ``std_error``, ``t_stat``,
    ``p_value``, ``ci_low``, ``ci_high`` and ``reference`` (true for the omitted
    year, whose estimate is zero by construction).
    """

    rows: list[dict[str, Any]]
    reference_year: int
    first_post_year: int
    df: int
    #: Joint Wald/F test that all pre-treatment coefficients are zero.
    pretrend_f: float | None = None
    pretrend_df: tuple[int, int] | None = None
    pretrend_p: float | None = None
    pretrend_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def event_study(panel: Panel) -> EventStudyResult:
    """Estimate leads and lags of the treatment effect.

    Model::

        y_it = alpha_i + gamma_t + sum_{k != ref} delta_k * treated_i * 1[t = k] + e_it

    with the last pre-treatment year as reference. Pre-treatment coefficients
    close to zero support the parallel-trends assumption; they are tested
    jointly with ``F = (d' V^-1 d) / q`` against ``F(q, G - 1)``.
    """
    years = panel.years
    first_post = panel.first_post_year
    reference = max(t for t in years if t < first_post)
    fe, cluster, n_nested = _fixed_effects(panel)
    est_years = [t for t in years if t != reference]
    columns = [((panel.year == t) & (panel.treated == 1)).astype(float) for t in est_years]
    X = np.column_stack([fe] + columns)
    beta, cov, _ = ols_cluster(X, panel.y, cluster, n_nested=n_nested)
    k0 = fe.shape[1]
    df = len(panel.regions) - 1

    rows: list[dict[str, Any]] = []
    for t in years:
        if t == reference:
            rows.append(
                {"year": t, "event_time": t - first_post, "estimate": 0.0, "std_error": None, "t_stat": None,
                 "p_value": None, "ci_low": None, "ci_high": None, "reference": True}
            )
            continue
        j = k0 + est_years.index(t)
        se, t_stat, p_value, lo, hi = _inference(float(beta[j]), float(cov[j, j]), df)
        rows.append(
            {"year": t, "event_time": t - first_post, "estimate": float(beta[j]), "std_error": se,
             "t_stat": t_stat, "p_value": p_value, "ci_low": lo, "ci_high": hi, "reference": False}
        )

    pre_idx = [k0 + i for i, t in enumerate(est_years) if t < first_post]
    q = len(pre_idx)
    f_stat = p_val = None
    dfs = None
    note = ""
    if q == 0:
        note = "only one pre-treatment year: no pre-trend coefficients to test"
    elif q > df:
        note = f"joint test skipped: {q} pre-treatment coefficients exceed the {df} cluster degrees of freedom"
    else:
        d = beta[pre_idx]
        V = cov[np.ix_(pre_idx, pre_idx)]
        scale = float(np.abs(np.diag(V)).max())
        if scale == 0.0 or np.linalg.cond(V) > 1e12:
            note = "joint test skipped: covariance of pre-treatment coefficients is singular"
        else:
            f_stat = float(d @ np.linalg.solve(V, d)) / q
            dfs = (q, df)
            p_val = f_sf(f_stat, q, df)
    return EventStudyResult(
        rows=rows, reference_year=reference, first_post_year=first_post, df=df,
        pretrend_f=f_stat, pretrend_df=dfs, pretrend_p=p_val, pretrend_note=note,
    )
