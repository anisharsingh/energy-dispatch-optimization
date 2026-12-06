"""Multi-day unit commitment with rolling windows.

The 24-hour model assumes the day starts from a state that already satisfies min up/down times, so
nothing carries over from yesterday. For a longer horizon that is not enough: a unit that started at
hour 22 must still be on at hour 27. This module adds that carry-over and then compares three ways of
scheduling the same week:

    perfect foresight   one solve over the whole horizon (the best any schedule can do)
    day by day          solve each 24 hours on its own, keep the result, move on
    rolling window      solve 48 hours (today plus tomorrow), keep today, move on

Each window starts from the state the previous one ended in: which units are on, their output, and how
many hours each has been in its current state. Demand and wind are known inside a window (perfect
foresight there); only how far ahead the solver can see changes between the three methods.

Demand for the week is real NYISO load scaled to the fleet (data/load_7day.csv, built by prepare_data.py).
Wind repeats the 24-hour profile each day.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from . import analysis as an
from . import model
from .data import BASE_GAS_PRICE, DATA_DIR, RESERVE_FRACTION, Inputs, marginal_costs

LONG = 10_000  # "hours in current state" for a unit with no carry-over at the start


def load_multiday_inputs(base: Inputs, path=DATA_DIR / "load_7day.csv") -> Inputs:
    """Same fleet, but with a multi-day load and the wind profile repeated each day."""
    df = pd.read_csv(path)
    load = df["load_mw"].astype(float).tolist()
    if len(load) % 24 != 0:
        raise ValueError("load_7day.csv must hold whole days (a multiple of 24 rows)")
    days = len(load) // 24
    return replace(base, load=load, wind_avail=list(base.wind_avail[:24]) * days)


def initial_state(inputs: Inputs) -> dict:
    th = inputs.thermal
    return {g: {"on": int(th.loc[g, "init_on"]), "p": float(th.loc[g, "init_p"]), "hours": LONG} for g in inputs.units}


def build_uc_window(inputs: Inputs, gas_price: float, reserve_frac: float, state: dict) -> pyo.ConcreteModel:
    """The unit-commitment model from model.py, started from `state` instead of an assumed clean start.

    Same constraints as model.build_uc. The only addition is carry-over: a unit that has been on for h
    hours must stay on for min_up - h more, and one that has been off for h hours must stay off for
    min_down - h more.
    """
    D = list(inputs.load)
    mc = marginal_costs(inputs, gas_price)
    th = inputs.thermal
    pmax, pmin = th["pmax"].to_dict(), th["pmin"].to_dict()
    noload, startup = th["noload"].to_dict(), th["startup"].to_dict()
    ut, dt = th["min_up"].astype(int).to_dict(), th["min_down"].astype(int).to_dict()
    ramp = th["ramp"].to_dict()
    units, hours = inputs.units, inputs.hours
    first = hours[0]

    m = pyo.ConcreteModel("unit_commitment_window")
    m.G = pyo.Set(initialize=units, ordered=True)
    m.T = pyo.Set(initialize=hours, ordered=True)
    m.p = pyo.Var(m.G, m.T, bounds=lambda m, g, t: (0, pmax[g]))
    m.u = pyo.Var(m.G, m.T, within=pyo.Binary)
    m.v = pyo.Var(m.G, m.T, within=pyo.Binary)
    m.w = pyo.Var(m.G, m.T, within=pyo.Binary)
    m.p_wind = pyo.Var(m.T, bounds=lambda m, t: (0, inputs.wind_avail[t]))

    m.balance = pyo.Constraint(m.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) + m.p_wind[t] + inputs.nuclear_mw == D[t])
    m.p_min = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] >= pmin[g] * m.u[g, t])
    m.p_max = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: m.p[g, t] <= pmax[g] * m.u[g, t])

    def state_rule(m, g, t):
        prev = state[g]["on"] if t == first else m.u[g, t - 1]
        return m.u[g, t] - prev == m.v[g, t] - m.w[g, t]

    m.state = pyo.Constraint(m.G, m.T, rule=state_rule)
    m.min_up = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: sum(m.v[g, k] for k in range(max(first, t - ut[g] + 1), t + 1)) <= m.u[g, t])
    m.min_down = pyo.Constraint(m.G, m.T, rule=lambda m, g, t: sum(m.w[g, k] for k in range(max(first, t - dt[g] + 1), t + 1)) <= 1 - m.u[g, t])

    def ramp_up_rule(m, g, t):
        prev_p = state[g]["p"] if t == first else m.p[g, t - 1]
        return m.p[g, t] - prev_p <= ramp[g] + pmax[g] * m.v[g, t]

    def ramp_down_rule(m, g, t):
        prev_p = state[g]["p"] if t == first else m.p[g, t - 1]
        return prev_p - m.p[g, t] <= ramp[g] + pmax[g] * m.w[g, t]

    m.ramp_up = pyo.Constraint(m.G, m.T, rule=ramp_up_rule)
    m.ramp_down = pyo.Constraint(m.G, m.T, rule=ramp_down_rule)
    m.reserve = pyo.Constraint(m.T, rule=lambda m, t: sum(pmax[g] * m.u[g, t] - m.p[g, t] for g in m.G) >= reserve_frac * D[t])

    # carry-over of min up / min down from before the window
    for g in units:
        if state[g]["on"]:
            left, value = max(0, ut[g] - state[g]["hours"]), 1
        else:
            left, value = max(0, dt[g] - state[g]["hours"]), 0
        for t in hours[:left]:
            m.u[g, t].fix(value)

    m.cost = pyo.Objective(
        expr=sum(mc[g] * m.p[g, t] + noload[g] * m.u[g, t] + startup[g] * m.v[g, t] for g in m.G for t in m.T)
        + inputs.nuclear_mc * inputs.nuclear_mw * len(hours),
        sense=pyo.minimize,
    )
    return m


def solve_window(inputs: Inputs, gas_price: float, reserve_frac: float, state: dict,
                 time_limit: float = 120, mip_rel_gap: float = 1e-6):
    m = build_uc_window(inputs, gas_price, reserve_frac, state)
    info = model.solve(m, time_limit=time_limit, mip_rel_gap=mip_rel_gap)
    if not info.optimal:
        raise RuntimeError(f"window did not solve: {info.termination}")
    return model.dispatch_table(m, inputs), model.commitment_table(m, inputs), info


def advance_state(state: dict, dispatch: pd.DataFrame, commitment: pd.DataFrame, inputs: Inputs) -> dict:
    """State after the hours in `commitment` have been implemented."""
    new = {g: dict(s) for g, s in state.items()}
    for t in commitment.index:
        for g in inputs.units:
            u = int(commitment.loc[t, g])
            if u == new[g]["on"]:
                new[g]["hours"] += 1
            else:
                new[g]["on"], new[g]["hours"] = u, 1
            new[g]["p"] = float(dispatch.loc[t, g])
    return new


def rolling_schedule(inputs: Inputs, gas_price: float = BASE_GAS_PRICE, reserve_frac: float = RESERVE_FRACTION,
                     window: int = 48, step: int = 24, time_limit: float = 120) -> dict:
    """Solve `window` hours, keep the first `step`, carry the state forward, repeat to the end."""
    T = len(inputs.load)
    state = initial_state(inputs)
    disp, comm, solves, seconds, worst_gap = [], [], 0, 0.0, 0.0
    for start in range(0, T, step):
        end = min(start + window, T)
        sub = replace(inputs, load=inputs.load[start:end], wind_avail=inputs.wind_avail[start:end])
        d, c, info = solve_window(sub, gas_price, reserve_frac, state, time_limit)
        keep = min(step, end - start)
        d, c = d.iloc[:keep].copy(), c.iloc[:keep].copy()
        d.index = c.index = pd.Index(range(start, start + keep), name="hour")
        state = advance_state(state, d, c, inputs)
        disp.append(d)
        comm.append(c)
        solves += 1
        seconds += info.solve_seconds
        worst_gap = max(worst_gap, info.mip_gap or 0.0)
    return {"dispatch": pd.concat(disp), "commitment": pd.concat(comm), "solves": solves,
            "solve_seconds": seconds, "worst_gap": worst_gap}


def schedule_cost(dispatch: pd.DataFrame, commitment: pd.DataFrame, inputs: Inputs, gas_price: float) -> dict:
    """Fuel and variable cost, no-load cost, start-up cost and nuclear energy for a finished schedule."""
    mc = marginal_costs(inputs, gas_price)
    th = inputs.thermal
    v, _ = an.starts_and_stops(commitment, inputs)
    fuel = sum(mc[g] * dispatch[g].sum() for g in inputs.units)
    noload = sum(th.loc[g, "noload"] * commitment[g].sum() for g in inputs.units)
    start = sum(th.loc[g, "startup"] * v[g].sum() for g in inputs.units)
    nuclear = inputs.nuclear_mc * inputs.nuclear_mw * len(inputs.load)
    return {"fuel_vom": float(fuel), "no_load": float(noload), "start_up": float(start),
            "nuclear": float(nuclear), "total": float(fuel + noload + start + nuclear),
            "starts": int(v.to_numpy().sum())}


def compare_methods(inputs: Inputs, gas_price: float = BASE_GAS_PRICE, reserve_frac: float = RESERVE_FRACTION,
                    lookahead: int = 48, time_limit: float = 300) -> dict:
    T = len(inputs.load)
    out = {}
    for name, window in [("perfect foresight", T), ("day by day", 24), (f"rolling {lookahead}h", lookahead)]:
        res = rolling_schedule(inputs, gas_price, reserve_frac, window=window, step=T if window == T else 24,
                               time_limit=time_limit)
        cost = schedule_cost(res["dispatch"], res["commitment"], inputs, gas_price)
        checks = an.verify_uc_solution(res["dispatch"], res["commitment"], inputs, reserve_frac, demand=inputs.load)
        out[name] = {**cost, "curtailed_mwh": float(res["dispatch"]["WIND_CURTAILED"].sum()),
                     "solves": res["solves"], "solve_seconds": res["solve_seconds"], "worst_gap": res["worst_gap"],
                     "checks_passed": bool(checks["passed"].all()),
                     "dispatch": res["dispatch"], "commitment": res["commitment"]}
    return out


def plot_schedules(results: dict, inputs: Inputs, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(n + 1, 1, figsize=(12, 2.0 * (n + 1) + 1), sharex=True,
                             gridspec_kw={"height_ratios": [1.2] + [1] * n})
    axes[0].plot(range(len(inputs.load)), inputs.load, color="black")
    axes[0].set_ylabel("Load, MW")
    axes[0].set_title("Demand and commitment schedule by method (dark = on)")
    for ax, (name, r) in zip(axes[1:], results.items()):
        ax.imshow(r["commitment"].T.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(r["commitment"].columns)))
        ax.set_yticklabels(r["commitment"].columns, fontsize=7)
        ax.set_ylabel(f"{name}\n${r['total'] / 1000:,.0f}k, {r['starts']} starts", fontsize=8)
    for d in range(24, len(inputs.load), 24):
        for ax in axes:
            ax.axvline(d - 0.5, color="gray", lw=0.5, ls=":")
    axes[-1].set_xlabel("Hour of the week")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_study(base: Inputs, gas_price: float, docs, reserve_frac: float = RESERVE_FRACTION) -> dict:
    path = DATA_DIR / "load_7day.csv"
    if not path.exists():
        print("data/load_7day.csv not found, skipping (build it with prepare_data.py)")
        return None
    week = pd.read_csv(path)
    inputs = load_multiday_inputs(base, path)
    results = compare_methods(inputs, gas_price, reserve_frac)
    plot_schedules(results, inputs, docs / "rolling_schedules.png")
    best = results["perfect foresight"]["total"]
    table = pd.DataFrame({
        name: {k: r[k] for k in ("total", "starts", "curtailed_mwh", "solves", "solve_seconds", "checks_passed")}
        for name, r in results.items()
    }).T
    table["extra_vs_perfect"] = table["total"] - best
    table["extra_vs_perfect_pct"] = 100 * (table["total"] / best - 1)
    table.to_csv(docs / "rolling_comparison.csv")
    for name, r in results.items():
        slug = name.replace(" ", "_")
        r["dispatch"].to_csv(docs / f"rolling_{slug}_dispatch.csv")
    return {"days": len(inputs.load) // 24, "first_date": str(week["date"].iloc[0]), "last_date": str(week["date"].iloc[-1]),
            "peak_mw": float(max(inputs.load)), "min_mw": float(min(inputs.load)),
            "methods": {name: {k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in row.items()}
                        for name, row in table.to_dict("index").items()}}
