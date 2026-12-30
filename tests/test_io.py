"""Tests for the input-output model and fiscal summary (hand-computed checks)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from zoneimpact import InputOutputError, IOModel, fiscal_summary, io_from_dict, load_io
from zoneimpact.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "io_table.json"

# Two-sector table used for hand calculations:
#   I - A = [[0.8, -0.3], [-0.4, 0.9]],  det = 0.72 - 0.12 = 0.6
#   L = (1 / 0.6) * [[0.9, 0.3], [0.4, 0.8]] = [[1.5, 0.5], [2/3, 4/3]]
A2 = [[0.2, 0.3], [0.4, 0.1]]
L2_HAND = np.array([[1.5, 0.5], [2.0 / 3.0, 4.0 / 3.0]])


def test_two_sector_leontief_inverse_matches_hand_calculation():
    model = IOModel(sectors=("S1", "S2"), A=A2)
    assert np.allclose(model.leontief_inverse(), L2_HAND)
    # output multipliers are the column sums: 1.5 + 2/3 and 0.5 + 4/3
    assert np.allclose(model.multipliers()["output_type1"], [13.0 / 6.0, 11.0 / 6.0])


def test_type1_impacts_of_a_shock_by_hand():
    model = IOModel(sectors=("S1", "S2"), A=A2, employment=[10.0, 4.0])
    impact = model.impacts([100.0, 0.0])
    # x = L f = first column of L times 100
    assert np.allclose(impact.by_sector["output"]["total"], [150.0, 200.0 / 3.0])
    assert np.allclose(impact.by_sector["output"]["indirect"], [50.0, 200.0 / 3.0])
    assert np.allclose(impact.by_sector["output"]["induced"], 0.0)
    assert impact.type2 is False
    # jobs: direct 10 * 100 ; total 10 * 150 + 4 * 66.667
    assert impact.totals["employment"]["direct"] == pytest.approx(1000.0)
    assert impact.totals["employment"]["total"] == pytest.approx(1500.0 + 800.0 / 3.0)
    # employment multiplier (ratio) for S1 = (10 * 1.5 + 4 * 2/3) / 10
    assert model.multipliers()["employment_type1"][0] == pytest.approx((15.0 + 8.0 / 3.0) / 10.0)


def test_one_sector_type2_closure_by_hand():
    # a = 0.2, h = 0.3, c = 0.5:  I - A* = [[0.8, -0.5], [-0.3, 1]], det = 0.65
    # L* = (1 / 0.65) * [[1, 0.5], [0.3, 0.8]]
    model = IOModel(sectors=("Only",), A=[[0.2]], income=[0.3], consumption=[0.5])
    assert np.allclose(model.closed_leontief_inverse(), np.array([[1.0, 0.5], [0.3, 0.8]]) / 0.65)
    mult = model.multipliers()
    assert mult["output_type1"][0] == pytest.approx(1.25)
    assert mult["output_type2"][0] == pytest.approx(1.0 / 0.65)
    assert mult["income_type1"][0] == pytest.approx(1.25)  # (0.3 * 1.25) / 0.3
    assert mult["income_type2"][0] == pytest.approx(1.0 / 0.65)
    impact = model.impacts([65.0])
    assert impact.totals["output"] == pytest.approx(
        {"direct": 65.0, "indirect": 16.25, "induced": 100.0 - 81.25, "total": 100.0}
    )
    assert impact.totals["income"]["total"] == pytest.approx(30.0)


def test_type2_identities_on_example_table():
    model, shock, _ = load_io(EXAMPLE)
    n = model.n
    closed = model.closed_leontief_inverse()
    # (I - A*) L* = I
    a_star = np.zeros((n + 1, n + 1))
    a_star[:n, :n], a_star[:n, n], a_star[n, :n] = model.A, model.consumption, model.income
    assert np.allclose((np.eye(n + 1) - a_star) @ closed, np.eye(n + 1))
    mult = model.multipliers()
    # household row of L* equals household income generated per unit of final demand
    assert np.allclose(closed[n, :n], mult["income_effect_type2"])
    assert (mult["output_type2"] > mult["output_type1"]).all()
    assert (mult["output_type1"] > 1.0).all()

    impact = model.impacts(shock)
    for measure, comps in impact.by_sector.items():
        assert np.allclose(comps["direct"] + comps["indirect"] + comps["induced"], comps["total"]), measure
        assert (comps["induced"] >= 0).all() and (comps["indirect"] >= -1e-12).all()
    # total impact = sum over sectors of (per-unit effect x shock)
    assert impact.totals["income"]["total"] == pytest.approx(float(mult["income_effect_type2"] @ shock))
    assert impact.totals["employment"]["total"] == pytest.approx(float(mult["employment_effect_type2"] @ shock))
    assert impact.totals["output"]["total"] == pytest.approx(float(mult["output_type2"] @ shock))


def test_impacts_are_linear_in_the_shock():
    model, shock, _ = load_io(EXAMPLE)
    base = model.impacts(shock).totals["output"]["total"]
    assert model.impacts(2.5 * shock).totals["output"]["total"] == pytest.approx(2.5 * base)
    by_name = model.impacts({"Construction": 10.0})
    assert by_name.shock.tolist() == [0.0, 0.0, 10.0, 0.0, 0.0]


def test_fiscal_summary_arithmetic():
    model = IOModel(
        sectors=("S1", "S2"), A=A2, employment=[10.0, 4.0], income=[0.2, 0.3], consumption=[0.3, 0.2],
        value_added=[0.35, 0.5],
    )
    impact = model.impacts([100.0, 50.0])
    summary = fiscal_summary(impact, {"labour_income": 0.1, "value_added": 0.05, "output": 0.01})
    t = impact.totals
    assert summary["jobs"] == t["employment"]
    assert summary["tax_revenue"]["labour_income"]["total"] == pytest.approx(0.1 * t["income"]["total"])
    assert summary["tax_revenue"]["value_added"]["direct"] == pytest.approx(0.05 * (35.0 + 25.0))
    expected = 0.1 * t["income"]["total"] + 0.05 * t["value_added"]["total"] + 0.01 * t["output"]["total"]
    assert summary["tax_revenue_total"]["total"] == pytest.approx(expected)
    assert fiscal_summary(impact)["tax_revenue_total"] is None


def test_fiscal_summary_rejects_bad_rates_and_missing_bases():
    impact = IOModel(sectors=("S1", "S2"), A=A2).impacts([1.0, 1.0])
    with pytest.raises(InputOutputError, match="value_added"):
        fiscal_summary(impact, {"value_added": 0.1})
    with pytest.raises(InputOutputError, match="between 0 and 1"):
        fiscal_summary(impact, {"output": 1.5})
    with pytest.raises(InputOutputError, match="unknown key"):
        fiscal_summary(impact, {"property": 0.1})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"A": [[0.2, 0.3]]}, "2 x 2"),
        ({"A": [[0.2, -0.3], [0.4, 0.1]]}, "negative coefficient"),
        ({"A": [[0.7, 0.3], [0.4, 0.1]]}, "column sums must be < 1"),
        ({"A": A2, "income": [0.2, 0.3]}, "Type II closure needs both"),
        ({"A": A2, "income": [0.5, 0.3], "consumption": [0.1, 0.1]}, "plus labour income"),
        ({"A": A2, "income": [0.2, 0.3], "consumption": [0.8, 0.5]}, "households cannot spend"),
        ({"A": A2, "employment": [1.0]}, "expected 2 values"),
        ({"A": A2, "employment": {"S9": 1.0}}, "unknown sector"),
        ({"A": A2, "income": [0.2, 0.3], "consumption": [0.2, 0.2], "value_added": [0.1, 0.4]}, "smaller than"),
    ],
)
def test_invalid_tables_raise_helpful_errors(kwargs, message):
    with pytest.raises(InputOutputError, match=message):
        IOModel(sectors=("S1", "S2"), **kwargs)


def test_io_from_dict_validation():
    with pytest.raises(InputOutputError, match="missing required field 'A'"):
        io_from_dict({"sectors": ["a"]})
    with pytest.raises(InputOutputError, match="unknown field"):
        io_from_dict({"sectors": ["a"], "A": [[0.1]], "shock": [1]})
    with pytest.raises(InputOutputError, match="final_demand_shock"):
        io_from_dict({"sectors": ["a"], "A": [[0.1]], "final_demand_shock": [1, 2]})
    model, shock, taxes = io_from_dict({"sectors": ["a"], "A": [[0.1]]})
    assert shock is None and taxes is None and not model.has_type2


def test_cli_io_example(tmp_path, capsys):
    out_path = tmp_path / "io.json"
    assert main(["io", str(EXAMPLE), "--json", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "OUTPUT MULTIPLIERS" in out and "JOBS AND FISCAL SUMMARY" in out
    assert "SYNTHETIC" in out
    out.encode("ascii")
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    totals = payload["impacts"]["totals"]["output"]
    assert totals["direct"] == pytest.approx(450.0)
    assert totals["total"] == pytest.approx(totals["direct"] + totals["indirect"] + totals["induced"])
    assert payload["fiscal"]["tax_revenue_total"]["total"] > 0

    bad = tmp_path / "bad.json"
    bad.write_text('{"sectors": ["a", "b"], "A": [[0.9, 0.1], [0.2, 0.1]]}')
    assert main(["io", str(bad)]) == 2
    assert "column sums must be < 1" in capsys.readouterr().err
