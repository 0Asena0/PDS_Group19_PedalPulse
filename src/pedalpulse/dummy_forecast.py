"""Made-up forecasts in the format of docs/forecast_contract.md, for building and testing the dashboard.

The numbers are a fixed daily profile times a random factor per station. They are not a model and must
never be shown as real results; the dashboard marks files with data_mode = "dummy".

Usage: uv run python -m pedalpulse.dummy_forecast [--start 2025-07-01] [--days 7]
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config
from .dataset import release_path

MODEL_VERSION = "dummy-v1"
OUT_DIR = config.DATA_DIR / "predictions"


def base_demand_profile(hour: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Typical pickups per hour: two commuter peaks on workdays, one broad peak at weekends."""
    weekend = 2.5 + 9.0 * np.exp(-0.5 * ((hour - 14.5) / 3.5) ** 2)
    workday = (
        1.8
        + 12.0 * np.exp(-0.5 * ((hour - 8.5) / 1.5) ** 2)
        + 15.0 * np.exp(-0.5 * ((hour - 17.5) / 2.0) ** 2)
    )
    return np.where(is_weekend, weekend, workday)


def generate_dummy_forecast(start: date, days: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = start + timedelta(days=days - 1)

    stations = pd.read_parquet(release_path("stations.parquet"), columns=["station_id", "is_cohort"])
    station_ids = sorted(stations.loc[stations["is_cohort"], "station_id"].astype(str))
    scale = rng.uniform(0.2, 1.5, size=len(station_ids))

    # hours and forecast origin from the calendar, so DST days get 23 or 25 hours (assumption E1)
    cal = pd.read_parquet(
        release_path("calendar.parquet"), columns=["hour_utc", "date_local", "hour_local", "is_weekend", "origin_utc"]
    )
    cal["date_local"] = pd.to_datetime(cal["date_local"]).dt.date
    cal = cal[(cal["date_local"] >= start) & (cal["date_local"] <= end)].reset_index(drop=True)
    if cal.empty:
        raise SystemExit(f"No calendar hours between {start} and {end}.")

    profile = base_demand_profile(cal["hour_local"].to_numpy(), cal["is_weekend"].to_numpy())
    n_hours, n_stations = len(cal), len(station_ids)
    mean = np.outer(scale, profile)  # stations x hours
    prediction = np.clip(mean * rng.lognormal(0.0, 0.15, size=mean.shape), 0.0, None)

    return pd.DataFrame(
        {
            "station_id": np.repeat(station_ids, n_hours),
            "target_start_utc": np.tile(pd.to_datetime(cal["hour_utc"], utc=True), n_stations),
            "origin_utc": np.tile(pd.to_datetime(cal["origin_utc"], utc=True).dt.as_unit("us"), n_stations),
            "target": "pickups",
            "prediction": prediction.ravel().astype("float64"),
            "model_version": MODEL_VERSION,
            "data_mode": "dummy",
            "fold": "",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 7, 1), help="first local day")
    parser.add_argument("--days", type=int, default=7, help="number of local days")
    args = parser.parse_args()

    df = generate_dummy_forecast(args.start, args.days)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{MODEL_VERSION}_dummy_all.parquet"
    df.to_parquet(path, index=False, compression="zstd")
    print(f"{len(df):,} rows, {df['station_id'].nunique()} stations -> {path}")


if __name__ == "__main__":
    main()
