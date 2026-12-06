"""Tests for the three extensions: two-bus network, rolling horizon, real forecast errors.  Run:  pytest

Like test_model.py, the solver-based tests solve the real models with HiGHS. The data-preparation
tests build small synthetic frames and need no solver.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import prepare_data
from src import analysis as an
from src import forecast_errors as fe
from src import model
from src import network as nw
from src import rolling as rl
from src.data import BASE_GAS_PRICE, RESERVE_FRACTION, Inputs, load_inputs


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


@pytest.fixture(scope="module")
def three_days(inputs):
    load = []
    for scale in (1.0, 0.92, 1.05):
        load += [x * scale for x in inputs.load]
    return replace(inputs, load=load, wind_avail=list(inputs.wind_avail) * 3)


# ---------------- two-bus network ----------------
def _tiny():
    th = pd.DataFrame({"pmax": [100.0, 100.0], "pmin": [0.0, 0.0], "heat_rate": [np.nan, np.nan],
                       "vom": [np.nan, np.nan], "fixed_mc": [10.0, 50.0]}, index=["CHEAP", "DEAR"])
    inp = Inputs(thermal=th, nuclear_mw=0.0, nuclear_mc=0.0, load=[80.0, 80.0], wind_avail=[0.0, 0.0])
    return inp, {"CHEAP": "A", "DEAR": "B", "NUC1": "A", "WIND": "A"}


def test_network_hand_case_prices_and_flow():
    # All 80 MW of load is on bus B, the cheap $10 unit is on A, the $50 unit is on B, the line holds 50 MW.
    # So 50 MW comes across, B's own unit makes 30, B's price is $50 and A's price is $10.
    inp, bus = _tiny()
    pr = nw.locational_prices(inp, bus, BASE_GAS_PRICE, line_limit=50.0, load_share_a=0.0)
    assert np.allclose(pr["flow_A_to_B"], 50.0)
    assert np.allclose(pr["price_A"], 10.0)
    assert np.allclose(pr["price_B"], 50.0)
    assert pr["congested"].all()


def test_network_without_a_limit_matches_single_bus(inputs):
    bus = nw.load_bus_map()
    two = nw.run_network_ed(inputs, bus, BASE_GAS_PRICE, nw.NO_LIMIT_MW)
    one = model.run_ed(inputs, BASE_GAS_PRICE)
    assert two.info.objective == pytest.approx(one.info.objective, abs=1e-3)


def test_tighter_line_never_cheaper(inputs):
    bus = nw.load_bus_map()
    costs = [nw.run_network_ed(inputs, bus, BASE_GAS_PRICE, lim).info.objective for lim in (600.0, 800.0, 1000.0, nw.NO_LIMIT_MW)]
    assert all(a >= b - 1e-6 for a, b in zip(costs, costs[1:]))


def test_price_gap_only_when_the_line_is_full(inputs):
    bus = nw.load_bus_map()
    pr = nw.locational_prices(inputs, bus, BASE_GAS_PRICE, 800.0)
    assert (pr.loc[~pr["congested"], "spread"].abs() < 1e-6).all()
    assert (pr.loc[pr["congested"], "spread"] >= -1e-6).all()


def test_minimum_feasible_limit_is_exact(inputs):
    bus = nw.load_bus_map()
    floor = nw.min_feasible_limit(inputs, bus)
    assert not nw.run_network_ed(inputs, bus, BASE_GAS_PRICE, floor - 1.0).info.optimal
    assert nw.run_network_ed(inputs, bus, BASE_GAS_PRICE, floor + 1.0).info.optimal


# ---------------- rolling horizon ----------------
def test_window_model_matches_the_single_day_model(inputs):
    uc = model.run_uc(inputs, BASE_GAS_PRICE)
    _, _, info = rl.solve_window(inputs, BASE_GAS_PRICE, RESERVE_FRACTION, rl.initial_state(inputs))
    assert info.objective == pytest.approx(uc.info.objective, abs=1e-3)


def test_min_up_time_carries_over_into_the_window(inputs):
    # CCGT2 has been on for 2 hours and needs 6, so it has to stay on for the first 4 hours of the window
    state = rl.initial_state(inputs)
    state["CCGT2"] = {"on": 1, "p": 140.0, "hours": 2}
    _, comm, _ = rl.solve_window(inputs, BASE_GAS_PRICE, RESERVE_FRACTION, state)
    assert comm["CCGT2"].iloc[:4].tolist() == [1, 1, 1, 1]


def test_cost_accounting_matches_the_solver(three_days):
    d, c, info = rl.solve_window(three_days, BASE_GAS_PRICE, RESERVE_FRACTION, rl.initial_state(three_days))
    assert rl.schedule_cost(d, c, three_days, BASE_GAS_PRICE)["total"] == pytest.approx(info.objective, abs=1e-3)


def test_rolling_schedules_are_feasible_and_never_beat_perfect_foresight(three_days):
    res = rl.compare_methods(three_days, BASE_GAS_PRICE, RESERVE_FRACTION)
    best = res["perfect foresight"]["total"]
    for name, r in res.items():
        assert r["checks_passed"], name
        assert r["total"] >= best - 1e-3, name
    # the carry-over check: min up/down times hold across the window boundaries too
    commit, disp = res["day by day"]["commitment"], res["day by day"]["dispatch"]
    checks = an.verify_uc_solution(disp, commit, three_days, RESERVE_FRACTION, demand=three_days.load)
    assert checks.loc["min up time", "passed"] and checks.loc["min down time", "passed"]


# ---------------- forecast errors ----------------
def test_a_perfect_forecast_costs_nothing(inputs):
    perfect = model.run_uc(inputs, BASE_GAS_PRICE)
    res = fe.day_cost(inputs, perfect.info.objective, np.zeros(24))
    assert res["status"] == "ok"
    assert res["extra_cost"] == pytest.approx(0.0, abs=1.0)


def test_forecast_error_never_beats_perfect_foresight(inputs):
    perfect = model.run_uc(inputs, BASE_GAS_PRICE)
    rng = np.random.default_rng(3)
    for _ in range(3):
        res = fe.day_cost(inputs, perfect.info.objective, rng.normal(0, 0.02, 24))
        if res["status"] == "ok":
            assert res["extra_cost"] >= -1e-6


def test_under_forecasting_shows_up_as_a_reserve_shortfall(inputs):
    perfect = model.run_uc(inputs, BASE_GAS_PRICE)
    res = fe.day_cost(inputs, perfect.info.objective, np.full(24, -0.08))
    assert res["status"] in ("reserve short", "unserved")
    if res["status"] == "reserve short":
        assert res["short_hours"] > 0 and res["worst_shortfall_mw"] > 0


# ---------------- data preparation (no solver) ----------------
def _hourly():
    idx = pd.date_range("2026-10-20", "2026-11-12 23:00", freq="h", tz="UTC")
    hr = idx.tz_convert("America/New_York").hour.to_numpy()
    return pd.DataFrame({"demand": 17000 + 3000 * np.exp(-((hr - 17) / 5.0) ** 2)}, index=idx)


def test_error_table_sign_and_daylight_saving_day_is_dropped():
    h = _hourly()
    oof = h.copy()
    oof["hgb"] = h["demand"] * 1.02
    oof["baseline_168h"] = h["demand"] * 0.97
    oof["is_holdout"] = True
    tab = prepare_data.forecast_error_table(oof, min_days=5)
    assert np.allclose(tab["hgb"], 0.02, atol=1e-4)
    assert np.allclose(tab["baseline_168h"], -0.03, atol=1e-4)
    assert "2026-11-01" not in set(tab["date"])         # the 25-hour day
    assert (tab.groupby("date").size() == 24).all()


def test_week_of_load_is_consecutive_and_scaled():
    week = prepare_data.week_of_load(_hourly(), peak_mw=1600.0)
    assert len(week) == 7 * 24
    assert week["load_mw"].max() == pytest.approx(1600.0, abs=0.1)
    days = pd.to_datetime(sorted(week["date"].unique()))
    assert (np.diff(days.to_numpy()).astype("timedelta64[D]").astype(int) == 1).all()


def test_tight_reserve_hours_really_have_no_slack(inputs):
    hours = fe.tight_reserve_hours(inputs, BASE_GAS_PRICE, RESERVE_FRACTION)
    perfect = model.run_uc(inputs, BASE_GAS_PRICE)
    pmax = inputs.thermal["pmax"].to_numpy()
    committed = (perfect.commitment[inputs.units].to_numpy() * pmax).sum(axis=1)
    slack = committed - perfect.dispatch[inputs.units].sum(axis=1).to_numpy() - RESERVE_FRACTION * np.array(inputs.load)
    assert all(slack[h] < 5.0 for h in hours)
    assert all(slack[h] >= 5.0 for h in range(24) if h not in hours)
