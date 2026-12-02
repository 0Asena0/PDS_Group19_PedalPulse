"""Station types (extension, station 10): k-means on the shape of each station's daily pickup profile.

Profile = mean pickups per local hour, separately for workdays and days off (weekend or holiday), divided by
the station's total so that only the shape counts, not the volume. Only observed hours up to the cohort
cut-off (2024-09-30) are used, so the clusters carry no information from the folds or the holdout and could
also be tested as a model feature.

k = 3 because the three groups have a clear meaning (morning peak, evening peak, flat); k = 4 only splits
off low-volume stations. The silhouette score is low for every k (0.12 to 0.29), so the profiles form a
continuum and the clusters are a simplification.

Writes data/processed/station_clusters.parquet, data/processed/station_cluster_profiles.parquet and
reports/figures/14_station_clusters.png.

Usage: uv run python -m pedalpulse.clusters
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config
from .dataset import SPLITS, release_path

N_CLUSTERS = 3
SEED = 19
CLUSTERS_PATH = config.PROCESSED_DIR / "station_clusters.parquet"
PROFILES_PATH = config.PROCESSED_DIR / "station_cluster_profiles.parquet"
FIGURE_PATH = config.FIGURES_DIR / "14_station_clusters.png"
COLORS = {"Residential (morning peak)": "#2563eb", "Workplace (evening peak)": "#ea580c", "Mixed / leisure": "#16a34a"}


def station_profiles() -> pd.DataFrame:
    """Mean pickups per station, day type and local hour (stations as rows, 48 columns)."""
    query = f"""
        SELECT s.station_id, c.is_weekend OR c.is_holiday AS day_off, s.hour_local, avg(s.pickups) AS pickups
        FROM read_parquet('{release_path(SPLITS["dev"])}') s
        JOIN read_parquet('{release_path("calendar.parquet")}') c USING (hour_utc)
        WHERE s.status = 'observed' AND s.date_local <= DATE '{config.SELECTION_CUTOFF}'
        GROUP BY ALL
    """
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        df = con.execute(query).df()
    return df.pivot_table(index="station_id", columns=["day_off", "hour_local"], values="pickups").fillna(0.0)


def name_clusters(profiles: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Name each cluster from its mean profile: evening-heavy with quiet days off, morning-heavy, or the rest."""
    stats = {}
    for c in np.unique(labels):
        p = profiles[labels == c]
        work, off = p[False], p[True]
        stats[c] = {
            "am": (work[[7, 8, 9]].sum(axis=1) / work.sum(axis=1)).mean(),
            "pm": (work[[16, 17, 18]].sum(axis=1) / work.sum(axis=1)).mean(),
            "off_ratio": (off.mean(axis=1) / work.mean(axis=1)).median(),
        }
    workplace = max(stats, key=lambda c: stats[c]["pm"] - stats[c]["off_ratio"])
    residential = max((c for c in stats if c != workplace), key=lambda c: stats[c]["am"])
    return {c: "Workplace (evening peak)" if c == workplace else "Residential (morning peak)" if c == residential
            else "Mixed / leisure" for c in stats}


def build_clusters() -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = station_profiles()
    shape = profiles.div(profiles.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    km = KMeans(N_CLUSTERS, n_init=20, random_state=SEED).fit(shape.to_numpy())
    names = name_clusters(profiles, km.labels_)
    print(f"k = {N_CLUSTERS}, silhouette {silhouette_score(shape.to_numpy(), km.labels_):.3f}")

    work, off = profiles[False], profiles[True]
    clusters = pd.DataFrame({
        "station_id": profiles.index.astype(str),
        "cluster": [names[c] for c in km.labels_],
        "mean_pickups": profiles.mean(axis=1).to_numpy(),
        "share_7_10": (work[[7, 8, 9]].sum(axis=1) / work.sum(axis=1)).to_numpy(),
        "share_16_19": (work[[16, 17, 18]].sum(axis=1) / work.sum(axis=1)).to_numpy(),
        "day_off_ratio": (off.mean(axis=1) / work.mean(axis=1)).to_numpy(),
    })
    # mean daily shape per cluster in percent of a day's pickups (each day type sums to 100), for dashboard and figure
    per_day = pd.concat(
        {d: profiles[d].div(profiles[d].sum(axis=1).replace(0, np.nan), axis=0) for d in (False, True)}, axis=1
    ).fillna(0.0)
    long = (per_day * 100).groupby(clusters["cluster"].to_numpy()).mean()
    long.index.name = "cluster"
    cluster_profiles = long.stack([0, 1], future_stack=True).rename("share_pct").reset_index()
    cluster_profiles.columns = ["cluster", "day_off", "hour_local", "share_pct"]
    return clusters, cluster_profiles


def plot(cluster_profiles: pd.DataFrame, clusters: pd.DataFrame) -> None:
    counts = clusters["cluster"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, day_off, title in zip(axes, (False, True), ("Workdays", "Weekends and holidays")):
        for name, color in COLORS.items():
            d = cluster_profiles[(cluster_profiles["cluster"] == name) & (cluster_profiles["day_off"] == day_off)]
            ax.plot(d["hour_local"], d["share_pct"], marker="o", ms=3, color=color, label=f"{name} ({counts.get(name, 0)})")
        ax.set(title=title, xlabel="local hour", xticks=range(0, 24, 3))
    axes[0].set_ylabel("share of the day's pickups (%)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    clusters, cluster_profiles = build_clusters()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clusters.to_parquet(CLUSTERS_PATH, index=False)
    cluster_profiles.to_parquet(PROFILES_PATH, index=False)
    plot(cluster_profiles, clusters)
    summary = clusters.groupby("cluster").agg(
        stations=("station_id", "size"), mean_pickups=("mean_pickups", "mean"),
        share_7_10=("share_7_10", "mean"), share_16_19=("share_16_19", "mean"), day_off_ratio=("day_off_ratio", "median"),
    )
    print(summary.round(3).to_string())
    print(f"-> {CLUSTERS_PATH}\n-> {FIGURE_PATH}")


if __name__ == "__main__":
    main()
