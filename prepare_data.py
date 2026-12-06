"""Build the two data files the extensions need from my load forecasting project.

    python prepare_data.py --forecasting ../weekly-energy-market-dashboard/forecasting

Reads
    forecasting/results/oof_predictions.csv   written by run_forecast.py
    forecasting/data/hourly.csv               written by clean.py
Writes
    data/forecast_errors.csv   hold-out forecast errors, one row per local day and hour, as a share of actual demand
    data/load_7day.csv         the last 7 complete local days of NYISO demand, scaled so the weekly peak equals this
                               fleet's 1,600 MW peak

Both files are small and committed, so run_all.py does not need the forecasting project to run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
TZ = "America/New_York"
MODELS = ["hgb", "operator_DF", "baseline_168h"]


def _local_days(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    local = out.index.tz_convert(TZ)
    out["date"] = local.strftime("%Y-%m-%d")
    out["hour"] = local.hour
    return out


def forecast_error_table(oof: pd.DataFrame, min_days: int = 20) -> pd.DataFrame:
    """(forecast - actual) / actual for each model, for complete local days in the hold-out period."""
    if "is_holdout" in oof.columns:
        oof = oof[oof["is_holdout"].astype(str).str.lower().eq("true")]
    oof = _local_days(oof)
    models = [m for m in MODELS if m in oof.columns and oof[m].notna().mean() > 0.9]
    if "hgb" not in models:
        raise SystemExit("oof_predictions.csv has no hgb column; run run_forecast.py first")
    cols = ["date", "hour", "demand"] + models
    df = oof[cols].dropna()
    for m in models:
        df[m] = (df[m] - df["demand"]) / df["demand"]
    full = df.groupby("date")["hour"].transform(lambda h: h.nunique() == 24 and len(h) == 24).astype(bool)
    df = df[full].drop(columns="demand").sort_values(["date", "hour"])
    if df["date"].nunique() < min_days:
        raise SystemExit(f"only {df['date'].nunique()} complete days found in the hold-out; expected at least {min_days}")
    return df.round(5).reset_index(drop=True)


def week_of_load(hourly: pd.DataFrame, peak_mw: float = 1600.0, days: int = 7) -> pd.DataFrame:
    """The latest `days` consecutive complete local days of demand, scaled to the fleet's peak."""
    d = _local_days(hourly[["demand"]].dropna())
    counts = d.groupby("date")["hour"].agg(lambda h: h.nunique() == 24 and len(h) == 24)
    complete = sorted(counts[counts].index)
    dates = pd.to_datetime(pd.Series(complete))
    run = []
    for day in reversed(range(len(dates))):
        if not run or (dates[day + 1] - dates[day]).days == 1:
            run.append(day)
        else:
            run = [day]
        if len(run) == days:
            break
    if len(run) < days:
        raise SystemExit(f"could not find {days} consecutive complete days of demand")
    picked = sorted(complete[i] for i in run)
    week = d[d["date"].isin(picked)].sort_values(["date", "hour"])
    scale = peak_mw / week["demand"].max()
    return pd.DataFrame({"date": week["date"].to_numpy(), "hour": week["hour"].to_numpy(),
                         "load_mw": (week["demand"] * scale).round(1).to_numpy()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecasting", required=True, help="path to the forecasting folder of the dashboard repo")
    ap.add_argument("--peak-mw", type=float, default=1600.0)
    args = ap.parse_args()
    fc = Path(args.forecasting).expanduser()
    oof_path, hourly_path = fc / "results" / "oof_predictions.csv", fc / "data" / "hourly.csv"
    for p in (oof_path, hourly_path):
        if not p.exists():
            raise SystemExit(f"{p} not found. Run the forecasting pipeline first (fetch_data.py, clean.py, run_forecast.py).")
    oof = pd.read_csv(oof_path, index_col=0, parse_dates=True)
    oof.index = pd.to_datetime(oof.index, utc=True)
    hourly = pd.read_csv(hourly_path, index_col="timestamp_utc", parse_dates=True)
    hourly.index = pd.to_datetime(hourly.index, utc=True)

    errors = forecast_error_table(oof)
    errors.to_csv(ROOT / "data" / "forecast_errors.csv", index=False)
    print(f"data/forecast_errors.csv: {errors['date'].nunique()} days, models {[c for c in errors.columns if c not in ('date', 'hour')]}")
    week = week_of_load(hourly, args.peak_mw)
    week.to_csv(ROOT / "data" / "load_7day.csv", index=False)
    print(f"data/load_7day.csv: {week['date'].iloc[0]} to {week['date'].iloc[-1]}, peak {week['load_mw'].max():.0f} MW, low {week['load_mw'].min():.0f} MW")


if __name__ == "__main__":
    main()
