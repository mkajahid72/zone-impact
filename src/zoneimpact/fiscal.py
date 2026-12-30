"""Module C: jobs and fiscal summary derived from input-output impacts.

Tax revenue is estimated by applying user-supplied *effective* rates to the
impact totals::

    revenue = t_labour * labour income + t_va * value added + t_output * output

Allowed keys in ``tax_rates``: ``labour_income``, ``value_added``, ``output``.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping

from .io_model import ImpactResult, InputOutputError

__all__ = ["TAX_BASES", "fiscal_summary", "validate_tax_rates"]

#: Tax-rate key -> impact measure the rate is applied to.
TAX_BASES: dict[str, str] = {"labour_income": "income", "value_added": "value_added", "output": "output"}

_COMPONENTS = ("direct", "indirect", "induced", "total")


def validate_tax_rates(raw: Any) -> dict[str, float]:
    """Check a ``tax_rates`` mapping and return it with float values."""
    if not isinstance(raw, Mapping):
        raise InputOutputError("tax_rates: expected an object such as {\"labour_income\": 0.08}")
    unknown = sorted(set(raw) - set(TAX_BASES))
    if unknown:
        raise InputOutputError(f"tax_rates: unknown key(s) {unknown}; allowed: {sorted(TAX_BASES)}")
    rates: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise InputOutputError(f"tax_rates['{key}']: must be a rate between 0 and 1, got {value!r}")
        rates[key] = float(value)
    return rates


def fiscal_summary(impact: ImpactResult, tax_rates: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Summarise jobs supported, labour income, value added and tax revenue.

    Parameters
    ----------
    impact:
        Result of :meth:`zoneimpact.io_model.IOModel.impacts`.
    tax_rates:
        Effective rates keyed by tax base (see :data:`TAX_BASES`). A rate whose
        base is not available in ``impact`` (for example ``value_added`` when no
        value-added coefficients were supplied) raises an error.

    Returns
    -------
    dict
        ``jobs``, ``labour_income``, ``value_added`` and ``output`` (each a dict
        of direct / indirect / induced / total, or ``None`` when unavailable),
        ``tax_revenue`` (per base, each split by component), ``tax_revenue_total``
        (by component) and the ``tax_rates`` applied.
    """
    rates = validate_tax_rates(tax_rates or {})
    totals = impact.totals

    def pick(measure: str) -> dict[str, float] | None:
        return dict(totals[measure]) if measure in totals else None

    revenue: dict[str, dict[str, float]] = {}
    revenue_total = {comp: 0.0 for comp in _COMPONENTS}
    for key, rate in rates.items():
        measure = TAX_BASES[key]
        if measure not in totals:
            raise InputOutputError(
                f"tax_rates['{key}'] needs the '{measure}' impact, which requires "
                f"'{measure}_coefficients' in the input-output data"
            )
        revenue[key] = {comp: rate * totals[measure][comp] for comp in _COMPONENTS}
        for comp in _COMPONENTS:
            revenue_total[comp] += revenue[key][comp]

    return {
        "jobs": pick("employment"),
        "labour_income": pick("income"),
        "value_added": pick("value_added"),
        "output": pick("output"),
        "tax_rates": rates,
        "tax_revenue": revenue,
        "tax_revenue_total": revenue_total if rates else None,
    }
