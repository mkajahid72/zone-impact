"""Plain-text (ASCII) report formatting for the command-line interface."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .did import DiDResult, EventStudyResult
from .io_model import ImpactResult, IOModel

__all__ = ["format_did_report", "format_io_report"]

_WIDTH = 78
_COMPONENTS = ("direct", "indirect", "induced", "total")


def _f(value: float | None, decimals: int = 3, width: int = 10) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return f"{'n/a':>{width}}"
    return f"{value:>{width},.{decimals}f}"


def _p(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def format_io_report(
    model: IOModel,
    impact: ImpactResult | None = None,
    fiscal: Mapping[str, Any] | None = None,
) -> str:
    """Render multipliers and, when a shock is given, impacts and the fiscal summary."""
    lines = ["=" * _WIDTH, "ZONEIMPACT - input-output (Leontief) impact analysis", "=" * _WIDTH]
    if model.name:
        lines.append(f"Model : {model.name}")
    if model.note:
        lines.append(f"Note  : {model.note}")
    if model.unit:
        lines.append(f"Unit  : {model.unit}")
    closure = "Type I and Type II (households endogenous)" if model.has_type2 else "Type I only"
    lines += [f"Sectors: {model.n}    Closure: {closure}", ""]

    mult = model.multipliers()
    name_w = min(28, max(len(s) for s in model.sectors) + 1)

    def table(title: str, columns: list[tuple[str, str, int]]) -> None:
        available = [(label, key, dec) for label, key, dec in columns if key in mult]
        if not available:
            return
        lines.extend([title, "-" * _WIDTH])
        lines.append(f"  {'Sector':<{name_w}}" + "".join(f"{label:>12}" for label, _, _ in available))
        for i, sector in enumerate(model.sectors):
            lines.append(
                f"  {sector[: name_w - 1]:<{name_w}}"
                + "".join(_f(float(mult[key][i]), dec, 12) for _, key, dec in available)
            )
        lines.append("")

    table(
        "OUTPUT MULTIPLIERS (total output per unit of final demand)",
        [("Type I", "output_type1", 3), ("Type II", "output_type2", 3)],
    )
    table(
        "INCOME MULTIPLIERS (effect = household income per unit of final demand)",
        [("Effect I", "income_effect_type1", 3), ("Effect II", "income_effect_type2", 3),
         ("Type I", "income_type1", 3), ("Type II", "income_type2", 3)],
    )
    table(
        "EMPLOYMENT MULTIPLIERS (effect = jobs per unit of final demand)",
        [("Effect I", "employment_effect_type1", 2), ("Effect II", "employment_effect_type2", 2),
         ("Type I", "employment_type1", 3), ("Type II", "employment_type2", 3)],
    )

    if impact is not None:
        lines += ["FINAL-DEMAND SHOCK", "-" * _WIDTH]
        for sector, value in zip(model.sectors, impact.shock):
            lines.append(f"  {sector[: name_w - 1]:<{name_w}}{_f(float(value), 1, 12)}")
        lines.append(f"  {'Total':<{name_w}}{_f(float(impact.shock.sum()), 1, 12)}")
        lines.append("")

        lines += ["OUTPUT IMPACT BY SECTOR", "-" * _WIDTH]
        lines.append(f"  {'Sector':<{name_w}}" + "".join(f"{c.capitalize():>12}" for c in _COMPONENTS))
        out = impact.by_sector["output"]
        for i, sector in enumerate(model.sectors):
            lines.append(
                f"  {sector[: name_w - 1]:<{name_w}}" + "".join(_f(float(out[c][i]), 1, 12) for c in _COMPONENTS)
            )
        lines.append("")

        lines += ["TOTAL IMPACTS", "-" * _WIDTH]
        lines.append(f"  {'Measure':<{name_w}}" + "".join(f"{c.capitalize():>12}" for c in _COMPONENTS))
        labels = {"output": "Output", "value_added": "Value added", "income": "Labour income",
                  "employment": "Employment (jobs)"}
        for measure in ("output", "value_added", "income", "employment"):
            if measure in impact.totals:
                dec = 0 if measure == "employment" else 1
                lines.append(
                    f"  {labels[measure]:<{name_w}}"
                    + "".join(_f(impact.totals[measure][c], dec, 12) for c in _COMPONENTS)
                )
        if not impact.type2:
            lines.append("  (induced effects are zero: no household closure data supplied)")
        lines.append("")

    if fiscal is not None:
        lines += ["JOBS AND FISCAL SUMMARY", "-" * _WIDTH]
        if fiscal.get("jobs"):
            lines.append(f"  Jobs supported (total)            : {_f(fiscal['jobs']['total'], 0, 14)}")
            lines.append(f"    of which direct                 : {_f(fiscal['jobs']['direct'], 0, 14)}")
        if fiscal.get("labour_income"):
            lines.append(f"  Labour income (total)             : {_f(fiscal['labour_income']['total'], 1, 14)}")
        if fiscal.get("value_added"):
            lines.append(f"  Value added (total)               : {_f(fiscal['value_added']['total'], 1, 14)}")
        names = {"labour_income": "labour income", "value_added": "value added", "output": "output"}
        for key, revenue in fiscal.get("tax_revenue", {}).items():
            rate = fiscal["tax_rates"][key] * 100.0
            label = f"Tax on {names[key]} ({rate:g}%)"
            lines.append(f"  {label:<34}: {_f(revenue['total'], 1, 14)}")
        if fiscal.get("tax_revenue_total"):
            lines.append(f"  Tax revenue (total)               : {_f(fiscal['tax_revenue_total']['total'], 1, 14)}")
        else:
            lines.append("  Tax revenue                       : no tax_rates supplied")
        lines.append("")
    lines.append("=" * _WIDTH)
    return "\n".join(lines)


def format_did_report(result: DiDResult, events: EventStudyResult | None = None) -> str:
    """Render a difference-in-differences estimate and optional event-study table."""
    r = result
    lines = ["=" * _WIDTH, "ZONEIMPACT - difference-in-differences (two-way fixed effects)", "=" * _WIDTH]
    lines.append(f"Outcome          : {r.outcome_label}")
    lines.append(
        f"Observations     : {r.n_obs:,}  ({r.n_regions} regions x {r.n_years} years, "
        f"{'balanced' if r.balanced else 'unbalanced'})"
    )
    lines.append(f"Regions          : {r.n_treated} treated, {r.n_control} control")
    lines.append(f"Treatment starts : {r.first_post_year}")
    lines.append("")
    lines += ["GROUP MEANS", "-" * _WIDTH]
    lines.append(f"  {'':<12}{'Pre':>12}{'Post':>12}{'Change':>12}")
    m = r.means
    for g in ("treated", "control"):
        pre, post = m[f"{g}_pre"], m[f"{g}_post"]
        lines.append(f"  {g.capitalize():<12}{_f(pre, 4, 12)}{_f(post, 4, 12)}{_f(post - pre, 4, 12)}")
    lines.append(f"  {'Difference-in-differences of raw means':<36}{_f(r.simple_did, 4, 12)}")
    lines.append("")
    lines += ["TREATMENT EFFECT (treated x post)", "-" * _WIDTH]
    lines.append(f"  Estimate               : {_f(r.estimate, 4, 12)}")
    lines.append(f"  Cluster-robust SE      : {_f(r.std_error, 4, 12)}   (clustered by region, G = {r.n_regions})")
    lines.append(f"  t statistic            : {_f(r.t_stat, 2, 12)}   (df = {r.df})")
    lines.append(f"  p-value (two-sided)    : {_p(r.p_value):>12}")
    lines.append(f"  95% confidence interval: [{r.ci_low:,.4f}, {r.ci_high:,.4f}]")
    if r.outcome_label.startswith("log("):
        pct = (math.exp(r.estimate) - 1.0) * 100.0
        lines.append(f"  Implied proportional effect: {pct:+.2f}%  (exp(estimate) - 1)")
    if r.n_regions < 30:
        lines.append(
            f"  Caution: only {r.n_regions} clusters; cluster-robust standard errors can be"
        )
        lines.append("  unreliable (typically too small) with few clusters.")
    lines.append("")

    if events is not None:
        lines += [f"EVENT STUDY (reference year {events.reference_year}; estimates are treated-control",
                  "differences relative to the reference year)", "-" * _WIDTH]
        lines.append(f"  {'Year':>6}{'Event time':>12}{'Estimate':>12}{'Std. err.':>12}{'p-value':>10}  Period")
        for row in events.rows:
            period = "post" if row["event_time"] >= 0 else "pre"
            if row["reference"]:
                lines.append(f"  {row['year']:>6}{row['event_time']:>12}{_f(0.0, 4, 12)}{'-':>12}{'-':>10}  reference")
            else:
                lines.append(
                    f"  {row['year']:>6}{row['event_time']:>12}{_f(row['estimate'], 4, 12)}"
                    f"{_f(row['std_error'], 4, 12)}{_p(row['p_value']):>10}  {period}"
                )
        if events.pretrend_f is not None:
            q, df = events.pretrend_df
            lines.append(
                f"  Joint pre-trend test: F({q}, {df}) = {events.pretrend_f:.3f}, p = {_p(events.pretrend_p)}"
            )
            lines.append("  (H0: all pre-treatment coefficients are zero, i.e. parallel pre-trends)")
        elif events.pretrend_note:
            lines.append(f"  Pre-trend test: {events.pretrend_note}")
        lines.append("")
    lines.append("=" * _WIDTH)
    return "\n".join(lines)
