"""Distance to the subway from OpenStreetMap (extension, station 10).

Downloads all subway entrances in New York City once from the Overpass API (OpenStreetMap) and computes for
every cohort station the distance to the nearest entrance and the number of entrances within 500 m.

This is a description, not a model feature: the final model (lightgbm-v1) is already tested on the holdout,
so a new feature could only be checked on the dev folds. The script compares pickups (data up to the cohort
cut-off) and, if a forecast file is given, the forecast error between distance classes.

OSM is today's map, not the map of 2023-2025. New York's subway entrances hardly changed in that time, but
the date of the download is saved with the data.

Writes data/raw/osm_subway_entrances.json (download), data/processed/station_osm.parquet,
reports/results/subway_distance.csv and reports/figures/17_subway_distance.png.

Usage: uv run python -m pedalpulse.osm [--predictions data/predictions/lightgbm-v1_validation_f4_all.parquet]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

from . import config
from .dataset import SPLITS, release_path

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# all five boroughs (south, west, north, east)
NYC_BBOX = (40.49, -74.27, 40.92, -73.68)
RAW_PATH = config.RAW_DIR / "osm_subway_entrances.json"
OUT_PATH = config.PROCESSED_DIR / "station_osm.parquet"
RESULTS_PATH = config.REPORTS_DIR / "results" / "subway_distance.csv"
FIGURE_PATH = config.FIGURES_DIR / "17_subway_distance.png"
EARTH_RADIUS_M = 6_371_000
DISTANCE_BINS = [0, 100, 250, 500, 1000, np.inf]
DISTANCE_LABELS = ["< 100 m", "100-250 m", "250-500 m", "500-1000 m", "> 1 km"]


def download_entrances() -> dict:
    """Subway entrances from Overpass, cached in data/raw so the download happens only once."""
    if RAW_PATH.exists():
        return json.loads(RAW_PATH.read_text())
    s, w, n, e = NYC_BBOX
    query = f'[out:json][timeout:120];node["railway"="subway_entrance"]({s},{w},{n},{e});out;'
    response = requests.post(OVERPASS_URL, data={"data": query}, timeout=180,
                             headers={"User-Agent": "PedalPulse student project (TU course)"})
    response.raise_for_status()
    data = response.json()
    data["downloaded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(data))
    return data


def entrances_table(data: dict) -> pd.DataFrame:
    rows = [{"lat": el["lat"], "lon": el["lon"]} for el in data["elements"] if el.get("type") == "node"]
    if not rows:
        raise SystemExit("No subway entrances in the OSM answer.")
    return pd.DataFrame(rows)


def station_distances(stations: pd.DataFrame, entrances: pd.DataFrame) -> pd.DataFrame:
    """Distance in metres to the nearest entrance and entrances within 500 m, with a haversine ball tree."""
    tree = BallTree(np.radians(entrances[["lat", "lon"]].to_numpy()), metric="haversine")
    points = np.radians(stations[["lat", "lng"]].to_numpy())
    dist, _ = tree.query(points, k=1)
    within = tree.query_radius(points, r=500 / EARTH_RADIUS_M, count_only=True)
    out = stations[["station_id"]].copy()
    out["subway_dist_m"] = dist[:, 0] * EARTH_RADIUS_M
    out["subway_entrances_500m"] = within
    out["subway_dist_class"] = pd.cut(out["subway_dist_m"], DISTANCE_BINS, labels=DISTANCE_LABELS, right=False)
    return out


def mean_pickups_until_cutoff() -> pd.DataFrame:
    query = f"""
        SELECT station_id, avg(pickups) AS mean_pickups
        FROM read_parquet('{release_path(SPLITS["dev"])}')
        WHERE status = 'observed' AND date_local <= DATE '{config.SELECTION_CUTOFF}'
        GROUP BY station_id
    """
    with duckdb.connect() as con:
        return con.execute(query).df()


def forecast_errors(predictions: Path) -> pd.DataFrame:
    """MAE and bias per station of a forecast file (forecast contract) against the observed hours."""
    split = "holdout" if "_test_" in predictions.name else "dev"
    query = f"""
        SELECT p.station_id, avg(abs(p.prediction - s.pickups)) AS mae, avg(p.prediction - s.pickups) AS bias,
               avg(s.pickups) AS mean_pickups_period
        FROM read_parquet('{predictions}') p
        JOIN read_parquet('{release_path(SPLITS[split])}') s
          ON s.station_id = p.station_id AND s.hour_utc = p.target_start_utc
        WHERE p.target = 'pickups' AND s.status = 'observed'
        GROUP BY p.station_id
    """
    with duckdb.connect() as con:
        return con.execute(query).df()


def summary(table: pd.DataFrame) -> pd.DataFrame:
    agg = {"stations": ("station_id", "size"), "mean_pickups": ("mean_pickups", "mean")}
    if "mae" in table:
        agg |= {"mae": ("mae", "mean"), "bias": ("bias", "mean"), "mean_pickups_period": ("mean_pickups_period", "mean")}
    out = table.groupby("subway_dist_class", observed=False).agg(**agg)
    if "mae" in out:
        out["mae_relative"] = out["mae"] / out["mean_pickups_period"]
    return out.reset_index()


def plot(table: pd.DataFrame, summ: pd.DataFrame) -> None:
    has_errors = "mae_relative" in summ
    fig, axes = plt.subplots(1, 2 if has_errors else 1, figsize=(11 if has_errors else 6, 3.6), squeeze=False)
    ax = axes[0, 0]
    ax.scatter(table["subway_dist_m"], table["mean_pickups"], s=6, alpha=0.4, color="#2563eb")
    ax.set(xscale="log", xlabel="distance to the nearest subway entrance (m)", ylabel="mean pickups per hour",
           title=f"Demand up to {config.SELECTION_CUTOFF}")
    if has_errors:
        ax = axes[0, 1]
        ax.bar(summ["subway_dist_class"].astype(str), summ["mae_relative"], color="#ea580c")
        for i, n in enumerate(summ["stations"]):
            ax.text(i, 0.01, f"n={n}", ha="center", va="bottom", fontsize=8, color="white")
        ax.set(ylabel="MAE / mean pickups", title="Forecast error relative to demand")
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=None, help="forecast file for the error comparison")
    args = parser.parse_args()

    data = download_entrances()
    entrances = entrances_table(data)
    stations = pd.read_parquet(release_path("stations.parquet"))
    stations = stations[stations["is_cohort"]].dropna(subset=["lat", "lng"])
    stations["station_id"] = stations["station_id"].astype(str)
    dist = station_distances(stations, entrances)
    dist["osm_downloaded_utc"] = data.get("downloaded_utc", "")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dist.to_parquet(OUT_PATH, index=False)
    print(f"{len(entrances):,} subway entrances, {len(dist):,} stations -> {OUT_PATH}")

    table = dist.merge(mean_pickups_until_cutoff(), on="station_id", how="left")
    if args.predictions is not None:
        table = table.merge(forecast_errors(args.predictions), on="station_id", how="left")
    summ = summary(table)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS_PATH, index=False)
    plot(table, summ)
    corr = table[["subway_dist_m", "mean_pickups"]].corr(method="spearman").iloc[0, 1]
    print(summ.round(3).to_string(index=False))
    print(f"Spearman correlation distance vs. pickups: {corr:.2f}")
    print(f"-> {RESULTS_PATH}\n-> {FIGURE_PATH}")


if __name__ == "__main__":
    main()
