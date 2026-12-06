"""Two-bus economic dispatch with a transmission limit.

The single-bus model treats the whole system as one copper plate. Here the same fleet is split
across two buses joined by one line, so cheap generation on one side can get stuck behind the limit.

    Bus A (generation pocket): nuclear, wind, CCGT1, CCGT2, and a share of the load
    Bus B (load pocket):       ST1, GT1, GT2, OIL1, and the rest of the load

Which unit sits on which bus is in data/bus_map.csv. The bus split, the load share and the line limit
are invented assumptions, like the rest of the fleet.

Flow f[t] is MW from A to B (negative means B to A) and must stay within +/- the line limit. The line
is lossless and there is only one of them, so no voltage angles are needed. Locational prices are found
the same way as everywhere else in this repo: re-solve with +1 MW of demand at one bus and take the
change in total cost.

This covers economic dispatch only. The unit-commitment model stays single bus.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from . import model
from .data import BASE_GAS_PRICE, DATA_DIR, Inputs, marginal_costs

LOAD_SHARE_A = 0.35      # share of system load sitting on bus A
LINE_LIMIT_MW = 800.0    # base-case limit on the A-B line (the sweep shows 550 to 1,000)
NO_LIMIT_MW = 10_000.0   # "no limit" for the comparison with the single-bus model
TOL = 1e-6


def load_bus_map(path=DATA_DIR / "bus_map.csv") -> dict[str, str]:
    df = pd.read_csv(path)
    return dict(zip(df["unit"], df["bus"]))


@dataclass
class NetworkResult:
    dispatch: pd.DataFrame | None   # MW by unit, plus NUC1, WIND and WIND_CURTAILED
    flow: pd.Series | None          # MW from A to B, by hour
    info: model.SolveInfo


def build_network_ed(inputs: Inputs, bus_of: dict[str, str], gas_price: float = BASE_GAS_PRICE,
                     line_limit: float = LINE_LIMIT_MW, load_share_a: float = LOAD_SHARE_A,
                     demand_a: list[float] | None = None, demand_b: list[float] | None = None) -> pyo.ConcreteModel:
    if demand_a is None or demand_b is None:
        demand_a = [d * load_share_a for d in inputs.load]
        demand_b = [d * (1 - load_share_a) for d in inputs.load]
    mc = marginal_costs(inputs, gas_price)
    pmax = inputs.thermal["pmax"].to_dict()
    units, hours = inputs.units, inputs.hours

    m = pyo.ConcreteModel("two_bus_dispatch")
    m.G = pyo.Set(initialize=units, ordered=True)
    m.T = pyo.Set(initialize=hours, ordered=True)
    m.p = pyo.Var(m.G, m.T, bounds=lambda m, g, t: (0, pmax[g]))
    m.p_wind = pyo.Var(m.T, bounds=lambda m, t: (0, inputs.wind_avail[t]))
    m.f = pyo.Var(m.T, bounds=(-line_limit, line_limit))  # MW from A to B

    nuc = {b: (inputs.nuclear_mw if bus_of["NUC1"] == b else 0.0) for b in ("A", "B")}

    def bus_supply(m, t, b):
        gen = sum(m.p[g, t] for g in m.G if bus_of[g] == b)
        wind = m.p_wind[t] if bus_of["WIND"] == b else 0.0
        return gen + wind + nuc[b]

    m.balance_A = pyo.Constraint(m.T, rule=lambda m, t: bus_supply(m, t, "A") - m.f[t] == demand_a[t])
    m.balance_B = pyo.Constraint(m.T, rule=lambda m, t: bus_supply(m, t, "B") + m.f[t] == demand_b[t])

    m.cost = pyo.Objective(
        expr=sum(mc[g] * m.p[g, t] for g in m.G for t in m.T) + inputs.nuclear_mc * inputs.nuclear_mw * len(hours),
        sense=pyo.minimize,
    )
    return m


def run_network_ed(inputs: Inputs, bus_of: dict[str, str], gas_price: float = BASE_GAS_PRICE,
                   line_limit: float = LINE_LIMIT_MW, load_share_a: float = LOAD_SHARE_A,
                   demand_a: list[float] | None = None, demand_b: list[float] | None = None) -> NetworkResult:
    m = build_network_ed(inputs, bus_of, gas_price, line_limit, load_share_a, demand_a, demand_b)
    info = model.solve(m)
    if not info.optimal:
        return NetworkResult(None, None, info)
    flow = pd.Series([pyo.value(m.f[t]) for t in inputs.hours], index=pd.Index(inputs.hours, name="hour"), name="flow_A_to_B_MW")
    return NetworkResult(model.dispatch_table(m, inputs), flow, info)


def min_feasible_limit(inputs: Inputs, bus_of: dict[str, str], load_share_a: float = LOAD_SHARE_A) -> float:
    """Smallest line limit that lets bus B serve its load, ignoring costs: the worst hour of
    (B load - everything B can generate itself)."""
    cap_b = sum(inputs.thermal.loc[g, "pmax"] for g in inputs.units if bus_of[g] == "B")
    need = []
    for t in inputs.hours:
        own = cap_b
        own += inputs.nuclear_mw if bus_of["NUC1"] == "B" else 0.0
        own += inputs.wind_avail[t] if bus_of["WIND"] == "B" else 0.0
        need.append(inputs.load[t] * (1 - load_share_a) - own)
    return float(max(max(need), 0.0))


def locational_prices(inputs: Inputs, bus_of: dict[str, str], gas_price: float = BASE_GAS_PRICE,
                      line_limit: float = LINE_LIMIT_MW, load_share_a: float = LOAD_SHARE_A) -> pd.DataFrame:
    """Hourly price at each bus, the line flow, and whether the line is at its limit."""
    dA = [d * load_share_a for d in inputs.load]
    dB = [d * (1 - load_share_a) for d in inputs.load]
    base = run_network_ed(inputs, bus_of, gas_price, line_limit, load_share_a, dA, dB)
    if not base.info.optimal:
        raise RuntimeError(f"two-bus dispatch did not solve: {base.info.termination}")
    rows = []
    for t in inputs.hours:
        prices = {}
        for bus in ("A", "B"):
            a, b = list(dA), list(dB)
            (a if bus == "A" else b)[t] += 1.0
            bump = run_network_ed(inputs, bus_of, gas_price, line_limit, load_share_a, a, b)
            prices[bus] = (bump.info.objective - base.info.objective) if bump.info.optimal else np.nan
        rows.append({"hour": t, "price_A": prices["A"], "price_B": prices["B"], "flow_A_to_B": base.flow[t],
                     "congested": bool(abs(base.flow[t]) >= line_limit - 1e-4)})
    out = pd.DataFrame(rows).set_index("hour")
    out["spread"] = out["price_B"] - out["price_A"]
    out.attrs["cost"] = base.info.objective
    out.attrs["curtailed_mwh"] = float(base.dispatch["WIND_CURTAILED"].sum())
    return out


def congestion_sweep(inputs: Inputs, bus_of: dict[str, str], limits, gas_price: float = BASE_GAS_PRICE,
                     load_share_a: float = LOAD_SHARE_A) -> pd.DataFrame:
    """Tighten the line and watch cost, congested hours and the price gap between the buses."""
    ref = run_network_ed(inputs, bus_of, gas_price, NO_LIMIT_MW, load_share_a).info.objective
    rows = []
    for lim in limits:
        pr = locational_prices(inputs, bus_of, gas_price, float(lim), load_share_a)
        rent = float((pr["flow_A_to_B"] * pr["spread"]).sum())  # congestion rent: flow x price gap
        rows.append({
            "line_limit_mw": float(lim),
            "total_cost": pr.attrs["cost"],
            "extra_cost_vs_no_limit": pr.attrs["cost"] - ref,
            "congested_hours": int(pr["congested"].sum()),
            "avg_spread": float(pr["spread"].mean()),
            "max_spread": float(pr["spread"].max()),
            "congestion_rent": rent,
            "curtailed_mwh": pr.attrs["curtailed_mwh"],
        })
    return pd.DataFrame(rows).set_index("line_limit_mw")


def plot_network(prices: pd.DataFrame, sweep: pd.DataFrame, line_limit: float, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = list(prices.index)
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # B is drawn thick and underneath, A thinner on top, so both stay visible when the prices are equal
    ax1.step(hours, prices["price_B"], where="mid", label="Bus B (load pocket)", color="crimson", lw=3.5)
    ax1.step(hours, prices["price_A"], where="mid", label="Bus A (generation pocket)", color="#4f81bd", lw=1.5)
    ax1.set_ylabel("Price, $/MWh")
    ax1.set_title(f"Locational prices with a {line_limit:,.0f} MW line")
    ax1.legend(fontsize=8)

    ax2.bar(hours, prices["flow_A_to_B"], color=["crimson" if c else "#9a9a9a" for c in prices["congested"]])
    ax2.axhline(line_limit, color="black", ls="--", lw=1)
    ax2.set_ylabel("Flow A to B, MW")
    ax2.set_xlabel("Hour of day")
    ax2.set_title("Line flow (red = at the limit)")

    ax3.bar(range(len(sweep)), sweep["extra_cost_vs_no_limit"] / 1000, color="#7ba7d9")
    ax3.set_xticks(range(len(sweep)))
    ax3.set_xticklabels([f"{x:,.0f}" for x in sweep.index])
    ax3.set_xlabel("Line limit, MW")
    ax3.set_ylabel("Extra daily cost vs no limit, $ thousands")
    ax3.set_title("Cost of congestion")
    ax4 = ax3.twinx()
    ax4.plot(range(len(sweep)), sweep["congested_hours"], color="crimson", marker="o")
    ax4.set_ylabel("Congested hours", color="crimson")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_study(inputs: Inputs, gas_price: float, docs) -> dict:
    """What run_all.py calls. Writes tables and a chart to docs/ and returns the numbers for the README."""
    bus_of = load_bus_map()
    floor = min_feasible_limit(inputs, bus_of)
    single = model.run_ed(inputs, gas_price)
    prices = locational_prices(inputs, bus_of, gas_price, LINE_LIMIT_MW)
    limits = [550.0, 600.0, 700.0, LINE_LIMIT_MW, 900.0, 1000.0]
    sweep = congestion_sweep(inputs, bus_of, limits, gas_price)
    prices.to_csv(docs / "network_prices.csv")
    sweep.to_csv(docs / "network_sweep.csv")
    plot_network(prices, sweep, LINE_LIMIT_MW, docs / "network.png")

    peak = int(np.argmax(inputs.load))
    row = sweep.loc[LINE_LIMIT_MW]
    out = {
        "line_limit_mw": LINE_LIMIT_MW, "load_share_a": LOAD_SHARE_A, "min_feasible_limit_mw": floor,
        "single_bus_cost": single.info.objective, "two_bus_cost": float(row["total_cost"]),
        "extra_cost": float(row["extra_cost_vs_no_limit"]),
        "congested_hours": int(row["congested_hours"]), "max_spread": float(row["max_spread"]),
        "avg_spread": float(row["avg_spread"]), "congestion_rent": float(row["congestion_rent"]),
        "peak_hour": peak, "peak_price_A": float(prices.loc[peak, "price_A"]),
        "peak_price_B": float(prices.loc[peak, "price_B"]),
        "sweep": [{"line_limit_mw": float(k), **{c: float(v) for c, v in r.items()}} for k, r in sweep.iterrows()],
    }
    return out
