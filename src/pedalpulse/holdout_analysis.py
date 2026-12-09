"""Where did the frozen model go wrong in the final test? A description of the holdout errors, after the test.

The model, its settings and its forecasts are fixed (tag model-v1); this only looks at the result, so nothing
here may feed back into the model. Needs the holdout file of data-v2 and the forecast file of the model-v1
release in data/predictions.

Usage: uv run python -m pedalpulse.holdout_analysis
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .dataset import load_station_hours, release_path
from .evaluate import PREDICTIONS_DIR, RESULTS_DIR
from .metrics import scores, scores_by

FORECASTS = PREDICTIONS_DIR / "lightgbm-v1_test_test_all.parquet"
FIGURE = config.FIGURES_DIR / "15_holdout_daily.png"


def joined() -> pd.DataFrame:
    """Forecasts next to the actual pickups, observed hours only, as in the scoring of the final test."""
    actual = load_station_hours("holdout")
    actual = actual[actual["status"] == "observed"]
    pred = pd.read_parquet(FORECASTS, columns=["station_id", "target_start_utc", "prediction"])
    pred = pred.rename(columns={"target_start_utc": "hour_utc"})
    return actual.merge(pred, on=["station_id", "hour_utc"], how="inner", validate="one_to_one")


def daily_weather() -> pd.DataFrame:
    """The weather that occurred (ERA5) per local day, to describe the worst days. Never a model input."""
    obs = pd.read_parquet(release_path("weather_observed.parquet"))
    cal = pd.read_parquet(release_path("calendar.parquet"), columns=["hour_utc", "date_local"])
    obs = obs.merge(cal, on="hour_utc")
    return obs.groupby("date_local").agg(rain_mm=("precipitation", "sum"), temp_mean=("temperature_2m", "mean"))


def daily(df: pd.DataFrame) -> pd.DataFrame:
    days = scores_by(df, "date_local")
    totals = df.groupby("date_local").agg(forecast=("prediction", "sum"), actual=("pickups", "sum"),
                                          holiday=("is_holiday", "max"), weekday=("weekday", "first"))
    days = days.merge(totals.reset_index(), on="date_local")
    days["date_local"] = pd.to_datetime(days["date_local"]).dt.date
    weather = daily_weather()
    weather.index = pd.to_datetime(weather.index).date
    return days.merge(weather, left_on="date_local", right_index=True, how="left")


def plot(days: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = pd.to_datetime(days["date_local"])
    axes[0].plot(x, days["actual"] / 1000, color="#999999", lw=1, label="actual")
    axes[0].plot(x, days["forecast"] / 1000, color="#2a6f97", lw=1.4, label="forecast")
    axes[0].set(ylabel="pickups per day (thousands)", title="All cohort stations, observed hours")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].bar(x, days["wape"], color="#2a6f97", width=1.0)
    axes[1].set(ylabel="WAPE per day")
    fig.suptitle("Final test, October 2025 to March 2026 (LightGBM, tag model-v1)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    df = joined()
    # The same rows as in holdout_metrics.json, so this must give the same MAE.
    print("overall", {k: round(v, 4) for k, v in scores(df["pickups"], df["prediction"]).items()})
    df["month"] = pd.to_datetime(df["date_local"]).dt.to_period("M").astype(str)
    months = scores_by(df, "month")
    sums = df.groupby("month")[["prediction", "pickups"]].sum()
    months["forecast_to_actual"] = (sums["prediction"] / sums["pickups"]).to_numpy()
    days = daily(df)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    months.to_csv(RESULTS_DIR / "holdout_errors_by_month.csv", index=False)
    days.to_csv(RESULTS_DIR / "holdout_errors_by_day.csv", index=False)
    print(months.round(3).to_string(index=False))
    cols = ["date_local", "weekday", "mae", "wape", "bias", "forecast", "actual", "rain_mm", "temp_mean", "holiday"]
    print("\nworst days by WAPE\n", days.nlargest(10, "wape")[cols].round(2).to_string(index=False))
    plot(days)


if __name__ == "__main__":
    main()
