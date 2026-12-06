"""What do real forecast errors cost in the unit-commitment schedule?

The earlier forecast-miss scenario used a stylized 3% error. This replaces it with the hour-by-hour
percentage errors from my day-ahead load forecasting project (the hold-out months): for each day and
each forecaster, the 24 errors are applied to this model's demand shape and the schedule is committed
on that wrong forecast.

    1. plan:     solve unit commitment on forecast demand = actual * (1 + error)
    2. realize:  fix that commitment, then serve the actual demand with only output levels free to move
    3. cost:     extra cost = realized cost - cost of the schedule that knew the actual demand

Extra cost is never negative, because the realized schedule is also feasible for the perfect-foresight
problem. If the fixed commitment cannot meet the reserve requirement on the actual demand, the day is
counted as "reserve short" (or "unserved" if even energy balance fails). Those days have no cost figure,
so they are left out of the cost averages and reported on their own, with how many hours were short and
by how many MW at worst. A forecaster that under-predicts shows up there rather than in the dollars.

The errors are percentages from NYISO load (about 15 to 30 GW) applied to this 1,600 MW stylized system,
so the dollar figures describe this fleet only. The forecaster comparison is the part that carries over.
Errors come from data/forecast_errors.csv, built by prepare_data.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import analysis as an
from . import model
from .data import BASE_GAS_PRICE, DATA_DIR, RESERVE_FRACTION, Inputs

LABELS = {"hgb": "Gradient boosting", "operator_DF": "NYISO day-ahead forecast", "baseline_168h": "Same hour last week"}


def load_error_profiles(path=DATA_DIR / "forecast_errors.csv") -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path)
    models = [c for c in df.columns if c not in ("date", "hour")]
    return df, models


def day_cost(inputs: Inputs, perfect_cost: float, errors: np.ndarray, gas_price: float = BASE_GAS_PRICE,
             reserve_frac: float = RESERVE_FRACTION) -> dict:
    """Plan on actual*(1+error), serve the actual demand, return the extra cost and what happened."""
    actual = list(inputs.load)
    forecast = [a * (1.0 + float(e)) for a, e in zip(actual, errors)]
    plan = model.run_uc(inputs, gas_price, demand=forecast, reserve_frac=reserve_frac)
    if not plan.info.optimal:
        return {"status": "plan infeasible", "extra_cost": np.nan, "planned_starts": np.nan}
    row = {"planned_starts": an.count_starts(plan.commitment, inputs)}
    real = model.run_uc_fixed(inputs, plan.commitment, gas_price, demand=actual, reserve_frac=reserve_frac)
    if real.info.optimal:
        return {**row, "status": "ok", "extra_cost": real.info.objective - perfect_cost}
    energy_only = model.run_uc_fixed(inputs, plan.commitment, gas_price, demand=actual, reserve_frac=0.0)
    if not energy_only.info.optimal:
        return {**row, "status": "unserved", "extra_cost": np.nan}
    return {**row, "status": "reserve short", "extra_cost": np.nan, **reserve_shortfall(inputs, plan.commitment, actual, reserve_frac)}


def reserve_shortfall(inputs: Inputs, commitment: pd.DataFrame, actual: list[float], reserve_frac: float) -> dict:
    """Best-case headroom gap: even if all available wind is used, how far are the committed units
    below the reserve requirement on the actual demand? (Ignores Pmin and ramp effects.)"""
    D = np.array(actual, dtype=float)
    committed_mw = (commitment[inputs.units].to_numpy() * inputs.thermal["pmax"].to_numpy()).sum(axis=1)
    thermal_needed = np.maximum(D - inputs.nuclear_mw - np.array(inputs.wind_avail), 0.0)
    gap = np.maximum(reserve_frac * D - (committed_mw - thermal_needed), 0.0)
    return {"short_hours": int((gap > 1e-6).sum()), "worst_shortfall_mw": float(gap.max())}


def tight_reserve_hours(inputs: Inputs, gas_price: float = BASE_GAS_PRICE, reserve_frac: float = RESERVE_FRACTION,
                        slack_mw: float = 5.0) -> list[int]:
    """Hours where the perfect-foresight schedule has less than `slack_mw` of spare headroom above the
    reserve requirement. A small under-forecast in those hours leaves reserve short."""
    uc = model.run_uc(inputs, gas_price, reserve_frac=reserve_frac)
    pmax = inputs.thermal["pmax"].to_numpy()
    committed = (uc.commitment[inputs.units].to_numpy() * pmax).sum(axis=1)
    headroom = committed - uc.dispatch[inputs.units].sum(axis=1).to_numpy()
    slack = headroom - reserve_frac * np.array(inputs.load)
    return [int(h) for h in np.where(slack < slack_mw)[0]]


def study(inputs: Inputs, gas_price: float = BASE_GAS_PRICE, reserve_frac: float = RESERVE_FRACTION,
          path=DATA_DIR / "forecast_errors.csv", max_days: int | None = None, verbose: bool = True) -> pd.DataFrame:
    errors, models = load_error_profiles(path)
    perfect = model.run_uc(inputs, gas_price, reserve_frac=reserve_frac)
    if not perfect.info.optimal:
        raise RuntimeError("perfect-foresight unit commitment did not solve")
    rows = []
    dates = list(errors["date"].unique())[:max_days]
    for i, d in enumerate(dates):
        day = errors[errors["date"] == d].sort_values("hour")
        if len(day) != 24:
            continue
        for m in models:
            e = day[m].to_numpy(dtype=float)
            rows.append({"date": d, "model": m, "mean_error_pct": 100 * e.mean(), "mean_abs_error_pct": 100 * np.abs(e).mean(),
                         **day_cost(inputs, perfect.info.objective, e, gas_price, reserve_frac)})
        if verbose and (i + 1) % 15 == 0:
            print(f"  {i + 1} of {len(dates)} days done")
    return pd.DataFrame(rows)


def summarize(days: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for m, g in days.groupby("model", sort=False):
        ok = g[g["status"] == "ok"]
        worst = ok.loc[ok["extra_cost"].idxmax()] if len(ok) else None
        out[m] = {
            "days": len(g),
            "bias_pct": g["mean_error_pct"].mean(),
            "mean_abs_error_pct": g["mean_abs_error_pct"].mean(),
            "mean_extra_cost": ok["extra_cost"].mean() if len(ok) else np.nan,
            "median_extra_cost": ok["extra_cost"].median() if len(ok) else np.nan,
            "p90_extra_cost": ok["extra_cost"].quantile(0.9) if len(ok) else np.nan,
            "worst_extra_cost": worst["extra_cost"] if worst is not None else np.nan,
            "worst_day": worst["date"] if worst is not None else "",
            "reserve_short_days": int((g["status"] == "reserve short").sum()),
            "worst_shortfall_mw": float(g["worst_shortfall_mw"].max()) if g["worst_shortfall_mw"].notna().any() else 0.0,
            "avg_short_hours": float(g["short_hours"].mean()) if g["short_hours"].notna().any() else 0.0,
            "unserved_days": int((g["status"] == "unserved").sum()),
            "plan_infeasible_days": int((g["status"] == "plan infeasible").sum()),
        }
    return pd.DataFrame(out).T


def plot_study(days: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = days[days["status"] == "ok"]
    models = list(days["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    data = [ok.loc[ok["model"] == m, "extra_cost"].to_numpy() / 1000 for m in models]
    axes[0].boxplot(data, showfliers=True)
    axes[0].set_xticklabels([LABELS.get(m, m) for m in models])   # set after, so older matplotlib versions work too
    axes[0].set_ylabel("Extra daily cost vs perfect forecast, $ thousands")
    axes[0].set_title("Cost of forecast error, by forecaster")
    for m in models:
        s = ok[ok["model"] == m]
        axes[1].scatter(s["mean_abs_error_pct"], s["extra_cost"] / 1000, s=14, alpha=0.6, label=LABELS.get(m, m))
    axes[1].set_xlabel("Mean absolute forecast error that day, %")
    axes[1].set_ylabel("Extra daily cost, $ thousands")
    axes[1].set_title("Bigger misses cost more")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_study(inputs: Inputs, gas_price: float, docs, reserve_frac: float = RESERVE_FRACTION) -> dict | None:
    """What run_all.py calls. Returns None if data/forecast_errors.csv has not been built."""
    path = DATA_DIR / "forecast_errors.csv"
    if not path.exists():
        print("data/forecast_errors.csv not found, skipping (build it with prepare_data.py)")
        return None
    days = study(inputs, gas_price, reserve_frac, path)
    days.to_csv(docs / "forecast_error_days.csv", index=False)
    tight = tight_reserve_hours(inputs, gas_price, reserve_frac)
    summ = summarize(days)
    summ.to_csv(docs / "forecast_error_summary.csv")
    plot_study(days, docs / "forecast_errors.png")
    print(summ.round(2).to_string())
    return {"models": {m: {k: (v if isinstance(v, str) else float(v)) for k, v in row.items()} for m, row in summ.to_dict("index").items()},
            "tight_reserve_hours": tight,
            "first_day": str(days["date"].min()), "last_day": str(days["date"].max()),
            "n_days": int(days["date"].nunique())}
