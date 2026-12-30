"""Tests for the difference-in-differences estimator and its statistics helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from zoneimpact import PanelError, did, event_study, load_panel, panel_from_records
from zoneimpact._stats import betainc, f_sf, t_ppf, t_sf_two_sided
from zoneimpact.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "panel.csv"


def make_records(
    n_regions=10, n_treated=4, years=range(2010, 2020), first_post=2015, effect=5.0, noise=0.0, seed=0,
    drop=(),
):
    """Synthetic panel: y = region effect + year effect + effect * treated * post + noise."""
    rng = np.random.default_rng(seed)
    alpha = rng.normal(100.0, 20.0, n_regions)
    gamma = np.cumsum(rng.normal(2.0, 1.0, len(list(years))))
    records = []
    for i in range(n_regions):
        for j, year in enumerate(years):
            if (i, year) in drop:
                continue
            treated, post = int(i < n_treated), int(year >= first_post)
            y = alpha[i] + gamma[j] + effect * treated * post + rng.normal(0.0, noise)
            records.append({"region": f"R{i:02d}", "year": year, "gdp": y, "treated": treated, "post": post})
    return records


# ------------------------------------------------------------------ distributions
def test_t_and_f_tail_probabilities_match_table_values():
    assert t_sf_two_sided(2.228, 10) == pytest.approx(0.05, abs=2e-4)  # t(0.975; 10) = 2.228
    assert t_sf_two_sided(12.706, 1) == pytest.approx(0.05, abs=1e-4)  # t(0.975; 1) = 12.706
    assert t_sf_two_sided(1.96, 1e6) == pytest.approx(0.05, abs=1e-4)  # normal limit
    assert t_sf_two_sided(0.0, 7) == pytest.approx(1.0)
    assert t_ppf(0.975, 10) == pytest.approx(2.2281, abs=1e-3)
    assert f_sf(4.96, 1, 10) == pytest.approx(0.05, abs=5e-4)  # F(0.95; 1, 10) = 4.96
    assert f_sf(3.33, 5, 10) == pytest.approx(0.05, abs=1e-3)  # F(0.95; 5, 10) = 3.33
    assert f_sf(2.228**2, 1, 10) == pytest.approx(t_sf_two_sided(2.228, 10))  # F(1, df) = t^2
    assert betainc(1.0, 1.0, 0.3) == pytest.approx(0.3)  # uniform CDF
    assert betainc(2.0, 1.0, 0.5) == pytest.approx(0.25)  # x^2


# --------------------------------------------------------------------------- DiD
def test_did_recovers_planted_effect_exactly_without_noise():
    result = did(panel_from_records(make_records(effect=5.0, noise=0.0)))
    assert result.estimate == pytest.approx(5.0, abs=1e-8)
    assert result.simple_did == pytest.approx(5.0, abs=1e-8)
    assert result.std_error == pytest.approx(0.0, abs=1e-8)
    assert (result.n_regions, result.n_treated, result.n_control, result.n_years) == (10, 4, 6, 10)
    assert result.first_post_year == 2015 and result.balanced


def test_did_recovers_planted_effect_with_noise_and_ci_covers_truth():
    records = make_records(n_regions=60, n_treated=25, effect=3.0, noise=1.0, seed=1)
    result = did(panel_from_records(records))
    assert result.estimate == pytest.approx(3.0, abs=0.5)  # about 3 standard errors
    assert result.ci_low < 3.0 < result.ci_high
    assert result.p_value < 1e-6
    assert result.df == 59
    # in a balanced panel the TWFE coefficient equals the 2x2 difference of means
    assert result.estimate == pytest.approx(result.simple_did, abs=1e-9)


def test_no_effect_is_not_significant_and_estimate_is_shift_invariant():
    records = make_records(n_regions=40, n_treated=15, effect=0.0, noise=1.0, seed=8)
    result = did(panel_from_records(records))
    assert abs(result.estimate) < 0.3
    assert result.p_value > 0.05
    shifted = [dict(r, gdp=r["gdp"] + 1000.0) for r in records]
    again = did(panel_from_records(shifted))
    assert again.estimate == pytest.approx(result.estimate, abs=1e-8)
    assert again.std_error == pytest.approx(result.std_error, abs=1e-8)


def test_cluster_robust_se_matches_independent_within_estimator():
    """Re-derive beta and its clustered SE by two-way demeaning (Frisch-Waugh)."""
    records = make_records(n_regions=20, n_treated=8, effect=2.0, noise=1.5, seed=12)
    result = did(panel_from_records(records))

    regions = sorted({r["region"] for r in records})
    years = sorted({r["year"] for r in records})
    Y = np.zeros((len(regions), len(years)))
    D = np.zeros_like(Y)
    for r in records:
        i, j = regions.index(r["region"]), years.index(r["year"])
        Y[i, j] = r["gdp"]
        D[i, j] = r["treated"] * r["post"]

    def demean(M):
        return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()

    y_t, d_t = demean(Y), demean(D)
    beta = (d_t * y_t).sum() / (d_t**2).sum()
    resid = y_t - beta * d_t
    G, N = len(regions), Y.size
    K = len(years) + 1  # constant + (T - 1) year dummies + treatment term
    meat = ((d_t * resid).sum(axis=1) ** 2).sum()
    variance = G / (G - 1) * (N - 1) / (N - K) * meat / (d_t**2).sum() ** 2

    assert result.estimate == pytest.approx(beta, abs=1e-9)
    assert result.std_error == pytest.approx(math.sqrt(variance), rel=1e-8)
    assert result.t_stat == pytest.approx(beta / math.sqrt(variance), rel=1e-8)


def test_unbalanced_panel_still_recovers_noise_free_effect():
    drop = {(0, 2011), (0, 2017), (5, 2010), (7, 2019), (9, 2015)}
    panel = panel_from_records(make_records(effect=4.0, noise=0.0, drop=drop))
    assert not panel.balanced
    result = did(panel)
    assert result.estimate == pytest.approx(4.0, abs=1e-8)
    assert result.n_obs == 100 - len(drop)


# ------------------------------------------------------------------- event study
def test_event_study_noise_free_pre_coefficients_zero_post_equal_effect():
    es = event_study(panel_from_records(make_records(effect=5.0, noise=0.0)))
    assert es.reference_year == 2014 and es.first_post_year == 2015
    assert [row["event_time"] for row in es.rows] == list(range(-5, 5))
    for row in es.rows:
        expected = 5.0 if row["event_time"] >= 0 else 0.0
        assert row["estimate"] == pytest.approx(expected, abs=1e-8)
    assert sum(row["reference"] for row in es.rows) == 1


def test_event_study_detects_a_planted_pre_trend():
    clean = make_records(n_regions=40, n_treated=15, effect=2.0, noise=0.5, seed=3)
    ok = event_study(panel_from_records(clean))
    assert ok.pretrend_df == (4, 39)
    assert ok.pretrend_p > 0.05

    trending = [dict(r, gdp=r["gdp"] + 0.8 * r["treated"] * (r["year"] - 2010)) for r in clean]
    bad = event_study(panel_from_records(trending))
    assert bad.pretrend_p < 0.001
    pre = [row["estimate"] for row in bad.rows if row["event_time"] < -1]
    assert pre == sorted(pre) and pre[0] < -2.0  # rising differential trend before treatment


def test_event_study_skips_joint_test_when_clusters_are_too_few():
    es = event_study(panel_from_records(make_records(n_regions=4, n_treated=2, noise=1.0, seed=2)))
    assert es.pretrend_f is None and "skipped" in es.pretrend_note


# ---------------------------------------------------------------------- validation
def test_log_outcome_gives_proportional_effect():
    # log(gdp) = (region effect + year effect + 10 * treated * post) / 100  ->  effect of 0.10 log points
    log_linear = [dict(r, gdp=math.exp(r["gdp"] / 100.0)) for r in make_records(effect=10.0, noise=0.0)]
    result = did(panel_from_records(log_linear, log=True))
    assert result.estimate == pytest.approx(0.10, abs=1e-9)
    assert result.outcome_label == "log(gdp)"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rs: rs.append(dict(rs[0])), "duplicate observation"),
        (lambda rs: rs[3].update(treated=1 - rs[3]["treated"]), "constant within a region"),
        (lambda rs: rs[3].update(post=1 - rs[3]["post"]), "staggered"),
        (lambda rs: [r.update(treated=1) for r in rs], "at least one treated and one control"),
        (lambda rs: [r.update(post=0) for r in rs], "pre-treatment and one post-treatment"),
        (lambda rs: rs[5].update(gdp="n/a"), "must be numeric"),
        (lambda rs: rs[5].update(year="20x5"), "must be an integer"),
        (lambda rs: rs[5].update(treated="maybe"), "must be 0/1"),
        (lambda rs: rs[5].pop("post"), "missing value for column 'post'"),
    ],
)
def test_invalid_panels_raise_helpful_errors(mutate, message):
    records = make_records(noise=0.1)
    mutate(records)
    with pytest.raises(PanelError, match=message):
        panel_from_records(records)


def test_log_of_non_positive_outcome_is_rejected():
    records = make_records()
    records[0]["gdp"] = -1.0
    with pytest.raises(PanelError, match="log of non-positive"):
        panel_from_records(records, log=True)


# ----------------------------------------------------------------------------- CLI
def test_load_example_panel_and_recover_planted_log_effect():
    panel = load_panel(EXAMPLE, log=True)  # comment lines starting with '#' are skipped
    assert len(panel.y) == 144 and panel.balanced
    result = did(panel)
    assert result.ci_low < 0.08 < result.ci_high  # planted effect of examples/make_panel.py
    assert result.estimate == pytest.approx(0.08, abs=0.02)


def test_cli_did_example(tmp_path, capsys):
    out_path = tmp_path / "did.json"
    assert main(["did", str(EXAMPLE), "--log", "--json", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "TREATMENT EFFECT" in out and "EVENT STUDY" in out and "Joint pre-trend test" in out
    out.encode("ascii")
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["did"]["n_regions"] == 12
    assert len(payload["event_study"]["rows"]) == 12

    assert main(["did", str(EXAMPLE), "--no-event-study"]) == 0
    assert "EVENT STUDY" not in capsys.readouterr().out
    assert main(["did", str(EXAMPLE), "--outcome", "income"]) == 2
    assert "missing required column" in capsys.readouterr().err

    bad = tmp_path / "bad.csv"
    bad.write_text("region,year,gdp,treated,post\nA,2010,1.0,0\n")
    assert main(["did", str(bad)]) == 2
    assert "line 2" in capsys.readouterr().err
