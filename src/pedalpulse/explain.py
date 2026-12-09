"""SHAP values for a saved LightGBM model (extension, station 10): which features drive the forecast.

LightGBM computes exact TreeSHAP values itself (predict with pred_contrib=True), so no extra package is
needed. The model has a Poisson objective, so the values are on the log scale of the forecast: a value
of +0.3 means the feature multiplies the forecast by exp(0.3), about 1.35. Values add up to the log
forecast of each row.

The script only reads a finished model and does not change or retrain it, so it does not touch the
holdout evaluation. By default it explains the f4 model on the f4 validation window (the same forecasts
as in the dashboard), on the fixed 200-station sample that the team develops on.

Writes reports/results/shap_importance.csv, reports/figures/15_shap_importance.png and
reports/figures/16_shap_dependence.png.

Usage: uv run python -m pedalpulse.explain [--model lightgbm-v1_f4_all] [--start 2025-07-01 --end 2025-09-30]
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from . import config
from .dataset import load_station_hours, release_path
from .evaluate import MODELS_DIR, dev_stations
from .features import CALENDAR_FEATURES, HISTORY_FEATURES, HOUR_LAG_DAYS, WEATHER_FEATURES, build_features
from .models import LGB_FEATURES, LightGBM, lgb_matrix

RESULTS_PATH = config.REPORTS_DIR / "results" / "shap_importance.csv"
IMPORTANCE_FIGURE = config.FIGURES_DIR / "15_shap_importance.png"
DEPENDENCE_FIGURE = config.FIGURES_DIR / "16_shap_dependence.png"
GROUPS = {
    **{f: "calendar" for f in CALENDAR_FEATURES},
    **{f: "past pickups" for f in HISTORY_FEATURES},
    **{f: "weather forecast" for f in WEATHER_FEATURES},
    "lat": "station", "lng": "station", "borough": "station", "station_id": "station",
}
GROUP_COLORS = {"past pickups": "#2563eb", "calendar": "#ea580c", "weather forecast": "#16a34a", "station": "#64748b"}
DEPENDENCE_FEATURES = ["hour_local", "mean_same_weekday_hour_4w", "temperature_2m", "precipitation"]


def load_rows(start: date, end: date, n_stations: int) -> pd.DataFrame:
    """Observed station-hours of the window with all model features (history starts early enough for the lags)."""
    split = "dev" if end <= config.DEV_END else "holdout"
    history_start = start - timedelta(days=max(HOUR_LAG_DAYS) + 2)
    hours = load_station_hours(split, stations=dev_stations(n_stations),
                               start_local=history_start.isoformat(), end_local=end.isoformat())
    if split == "holdout" and history_start <= config.DEV_END:
        # the lags of early October come from late September in the dev file
        earlier = load_station_hours("dev", stations=dev_stations(n_stations),
                                     start_local=history_start.isoformat(), end_local=config.DEV_END.isoformat())
        hours = pd.concat([earlier, hours], ignore_index=True)
    rows = build_features(hours, pd.read_parquet(release_path("stations.parquet")))
    in_window = (pd.to_datetime(rows["date_local"]).dt.date >= start) & (rows["status"] == "observed")
    return rows[in_window].reset_index(drop=True)


def shap_values(model: LightGBM, rows: pd.DataFrame) -> pd.DataFrame:
    x = lgb_matrix(rows, model.boroughs, model.stations)
    contrib = model.model.predict(x, num_iteration=model.rounds, pred_contrib=True)
    # last column is the expected value (the log forecast of an average row), the rest one per feature
    out = pd.DataFrame(contrib[:, :-1], columns=LGB_FEATURES, index=rows.index)
    out["base_value"] = contrib[:, -1]
    return out


def importance(values: pd.DataFrame) -> pd.DataFrame:
    table = values[LGB_FEATURES].abs().mean().rename("mean_abs_shap").to_frame()
    table["group"] = [GROUPS[f] for f in table.index]
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table.sort_values("mean_abs_shap", ascending=False).rename_axis("feature").reset_index()


def plot_importance(table: pd.DataFrame, title: str) -> None:
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(t["feature"], t["mean_abs_shap"], color=[GROUP_COLORS[g] for g in t["group"]])
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()], frameon=False,
              loc="lower right", fontsize=8)
    ax.set(xlabel="mean |SHAP| (log scale of the forecast)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(IMPORTANCE_FIGURE, dpi=150)
    plt.close(fig)


def plot_dependence(rows: pd.DataFrame, values: pd.DataFrame, seed: int = 19) -> None:
    sample = rows.sample(min(len(rows), 20_000), random_state=seed).index  # fewer dots, readable plot
    fig, axes = plt.subplots(1, len(DEPENDENCE_FEATURES), figsize=(14, 3.4), sharey=True)
    for ax, feature in zip(axes, DEPENDENCE_FEATURES):
        ax.scatter(rows.loc[sample, feature], values.loc[sample, feature], s=2, alpha=0.15, color=GROUP_COLORS[GROUPS[feature]])
        ax.axhline(0, color="#94a3b8", lw=0.8)
        ax.set(xlabel=feature)
        if feature == "mean_same_weekday_hour_4w":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(left=0)
    axes[0].set_ylabel("SHAP value (log scale)")
    fig.suptitle("How single features move the forecast (one dot per station-hour)", fontsize=10)
    fig.tight_layout()
    fig.savefig(DEPENDENCE_FIGURE, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="lightgbm-v1_f4_all", help="folder name in data/models")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 7, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 9, 30))
    parser.add_argument("--stations", type=int, default=200, help="size of the fixed station sample")
    parser.add_argument("--rows", type=int, default=50_000, help="random station-hours to explain (SHAP is slow)")
    args = parser.parse_args()

    path = MODELS_DIR / args.model
    if not (path / "model.txt").exists():
        raise SystemExit(f"No model in {path}. Put model.txt and meta.json from modelling there.")
    model = LightGBM.load(path)
    rows = load_rows(args.start, args.end, args.stations)
    # a fixed random sample of hours: the mean |SHAP| is stable long before all rows are used
    rows = rows.sample(min(len(rows), args.rows), random_state=19).reset_index(drop=True)
    values = shap_values(model, rows)

    # check: base value + all SHAP values must give the model's own log forecast
    log_pred = np.log(model.predict(rows))
    gap = np.abs(values[LGB_FEATURES].sum(axis=1) + values["base_value"] - log_pred).max()
    print(f"{len(rows):,} rows, {args.stations} stations, max gap to the forecast {gap:.1e}")

    table = importance(values).assign(model=args.model, start=args.start, end=args.end, rows=len(rows))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    plot_importance(table, f"SHAP importance of {args.model}\n{args.start} to {args.end}, {len(rows):,} station-hours")
    plot_dependence(rows, values)
    print(table.groupby("group")["share"].sum().sort_values(ascending=False).round(3).to_string())
    print(table.head(10).round(4).to_string(index=False))
    print(f"-> {RESULTS_PATH}\n-> {IMPORTANCE_FIGURE}\n-> {DEPENDENCE_FIGURE}")


if __name__ == "__main__":
    main()
