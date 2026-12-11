import json
import sys
from datetime import date, timedelta
from html import escape
from pathlib import Path
from urllib.parse import quote

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

# make the pedalpulse package importable also without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pedalpulse import config  # noqa: E402
from pedalpulse.dataset import SPLITS, load_station_hours, release_path  # noqa: E402

st.set_page_config(
    page_title="PedalPulse – NYC Citi Bike Demand Forecast",
    page_icon="🚲",
    layout="wide",
)

# forecasts from modelling (B), format see docs/forecast_contract.md
PREDICTIONS_DIR = config.DATA_DIR / "predictions"
DASHBOARD_CSS = Path(__file__).with_name("dashboard.css")
FORECAST_COLOR = "#2672d8"
ACTUAL_COLOR = "#087e74"
BASELINE_COLOR = "#66788e"
OVER_COLOR = "#ce651d"
UNDER_COLOR = "#227ca7"
LOCAL_TZ = config.TIMEZONE
MODE_LABELS = {
    "dummy": "Dummy (made-up numbers)",
    "validation": "Validation backtest",
    "test": "Test (final holdout)",
}

def split_for_day(day: date) -> str:
    return "dev" if day <= config.DEV_END else "holdout"


def split_available(split: str) -> bool:
    return (config.RELEASE_DIR / SPLITS[split]).exists()


def local_day_bounds_utc(day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day).tz_localize(LOCAL_TZ).tz_convert("UTC")
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(LOCAL_TZ).tz_convert("UTC")
    return start, end


def list_prediction_files() -> list[Path]:
    if not PREDICTIONS_DIR.exists():
        return []
    # real forecasts first, dummy files last
    return sorted(PREDICTIONS_DIR.glob("*.parquet"), key=lambda f: ("_dummy_" in f.name, f.name))


@st.cache_data
def read_file_info(path: str) -> dict:
    with duckdb.connect() as con:
        row = con.execute(
            f"""
            SELECT any_value(model_version), any_value(data_mode), any_value(fold),
                   count(DISTINCT station_id), count(*)
            FROM read_parquet('{path}')
            WHERE target = 'pickups'
            """
        ).fetchone()
        hours = con.execute(
            f"SELECT DISTINCT target_start_utc FROM read_parquet('{path}') WHERE target = 'pickups'"
        ).df()["target_start_utc"]
    local_dates = sorted(pd.to_datetime(hours, utc=True).dt.tz_convert(LOCAL_TZ).dt.date.unique())
    return {
        "model_version": str(row[0]),
        "data_mode": str(row[1]),
        "fold": "" if row[2] is None else str(row[2]),
        "n_stations": int(row[3]),
        "n_rows": int(row[4]),
        "dates": local_dates,
    }


@st.cache_data
def load_stations() -> pd.DataFrame:
    df = pd.read_parquet(release_path("stations.parquet"))
    df = df[df["is_cohort"]].copy()
    df["station_id"] = df["station_id"].astype(str)
    df = df.rename(columns={"name": "station_name", "lng": "lon"})
    df["borough"] = df["borough"].fillna("Unknown")
    return df[["station_id", "station_name", "lat", "lon", "borough"]].drop_duplicates("station_id")


@st.cache_data
def load_context_hourly() -> pd.DataFrame:
    cal = pd.read_parquet(release_path("calendar.parquet"))[["hour_utc", "weekday", "is_holiday", "holiday_name"]]
    w = pd.read_parquet(release_path("weather_forecast.parquet"))[
        ["hour_utc", "temperature_2m", "precipitation", "wind_speed_10m"]
    ]
    return cal.merge(w, on="hour_utc", how="left")


def load_actuals_day(day: date) -> pd.DataFrame:
    """Observed station hours of one local day via Benjamin's loader (empty if the split is not downloaded)."""
    split = split_for_day(day)
    if not split_available(split):
        return pd.DataFrame(columns=["station_id", "hour_utc", "hour_local", "pickups", "status"])
    df = load_station_hours(
        split,
        with_calendar=False,
        with_weather=False,
        start_local=day.isoformat(),
        end_local=day.isoformat(),
    )
    return df[["station_id", "hour_utc", "hour_local", "pickups", "status"]]


@st.cache_data
def load_forecasts(path: str, day: date) -> pd.DataFrame:
    start_utc, end_utc = local_day_bounds_utc(day)
    with duckdb.connect() as con:
        preds = con.execute(
            f"""
            SELECT station_id, target_start_utc, origin_utc, prediction, model_version, data_mode, fold
            FROM read_parquet('{path}')
            WHERE target = 'pickups' AND target_start_utc >= ? AND target_start_utc < ?
            """,
            [start_utc.to_pydatetime(), end_utc.to_pydatetime()],
        ).df()
    preds["station_id"] = preds["station_id"].astype(str)
    preds["target_start_utc"] = pd.to_datetime(preds["target_start_utc"], utc=True)
    preds["origin_utc"] = pd.to_datetime(preds["origin_utc"], utc=True)

    # actual pickups and status come from the station-hour tables (forecast contract)
    actuals = load_actuals_day(day).rename(columns={"hour_utc": "target_start_utc"})
    actuals["target_start_utc"] = pd.to_datetime(actuals["target_start_utc"], utc=True)
    df = preds.merge(actuals, on=["station_id", "target_start_utc"], how="left")
    df["status"] = df["status"].fillna("no_actuals")
    # inactive and dst_repeat hours are not used for errors (data contract), so they count as missing here
    df["pickups"] = df["pickups"].where(df["status"] == "observed").astype(float)

    # 7-day baseline: same local hour one week earlier, known at the forecast origin
    lag = load_actuals_day(day - timedelta(days=7))
    lag = lag[lag["status"] == "observed"][["station_id", "hour_local", "pickups"]]
    lag = lag.rename(columns={"pickups": "baseline_prediction"})

    local_dt = df["target_start_utc"].dt.tz_convert(LOCAL_TZ)
    df["local_date"] = local_dt.dt.date
    df["local_hour"] = local_dt.dt.hour
    df = df.drop(columns=["hour_local"], errors="ignore").merge(
        lag, left_on=["station_id", "local_hour"], right_on=["station_id", "hour_local"], how="left"
    )
    df["baseline_prediction"] = df["baseline_prediction"].astype(float)

    # fall-back day: the repeated 01:00 hour has no pickups by construction, keep only the first one
    df = df.sort_values("target_start_utc").drop_duplicates(["station_id", "local_hour"], keep="first")
    return df.drop(columns=["hour_local"])


@st.cache_data
def compute_file_metrics(path: str, fold: str) -> dict | None:
    """MAE etc. of the whole prediction file against observed hours, plus the 7-day baseline on the same rows."""
    split = "holdout" if fold == "test" else "dev"
    if not split_available(split):
        return None
    hours = release_path(SPLITS[split])
    lag_files = [release_path(SPLITS[s]) for s in ("dev", "holdout") if split_available(s)]
    lag_src = " UNION ALL ".join(f"SELECT * FROM read_parquet('{f}')" for f in lag_files)
    query = f"""
        WITH p AS (
            SELECT station_id, target_start_utc AS hour_utc, prediction
            FROM read_parquet('{path}') WHERE target = 'pickups'
        ),
        j AS (
            SELECT p.prediction, s.pickups, l.pickups AS baseline
            FROM p
            JOIN read_parquet('{hours}') s USING (station_id, hour_utc)
            LEFT JOIN ({lag_src}) l
              ON l.station_id = s.station_id AND l.hour_local = s.hour_local
             AND l.date_local = s.date_local - INTERVAL 7 DAY AND l.status = 'observed'
            WHERE s.status = 'observed'
        )
        SELECT
            count(*), avg(abs(prediction - pickups)), sqrt(avg(power(prediction - pickups, 2))),
            avg(prediction - pickups), sum(abs(prediction - pickups)) / sum(pickups),
            count(baseline),
            avg(abs(prediction - pickups)) FILTER (WHERE baseline IS NOT NULL),
            avg(abs(baseline - pickups)), sqrt(avg(power(baseline - pickups, 2))),
            avg(baseline - pickups), sum(abs(baseline - pickups)) / sum(pickups) FILTER (WHERE baseline IS NOT NULL)
        FROM j
    """
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        r = con.execute(query).fetchone()
    if not r[0]:
        return None
    return {
        "n": int(r[0]), "mae": r[1], "rmse": r[2], "bias": r[3], "wape": r[4],
        "n_common": int(r[5]), "mae_common": r[6],
        "base_mae": r[7], "base_rmse": r[8], "base_bias": r[9], "base_wape": r[10],
    }


@st.cache_data
def compute_period_errors(path: str, fold: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Errors of the whole forecast file per local day and per station (observed hours only)."""
    split = "holdout" if fold == "test" else "dev"
    if not split_available(split):
        return None
    joined = f"""
        SELECT s.station_id, s.date_local, p.prediction, s.pickups
        FROM read_parquet('{path}') p
        JOIN read_parquet('{release_path(SPLITS[split])}') s
          ON s.station_id = p.station_id AND s.hour_utc = p.target_start_utc
        WHERE p.target = 'pickups' AND s.status = 'observed'
    """
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        daily = con.execute(f"""
            SELECT date_local, avg(abs(prediction - pickups)) AS mae, avg(prediction - pickups) AS bias,
                   sum(prediction) AS forecast, sum(pickups) AS actual
            FROM ({joined}) GROUP BY date_local ORDER BY date_local
        """).df()
        per_station = con.execute(f"""
            SELECT station_id, avg(abs(prediction - pickups)) AS mae, avg(prediction - pickups) AS bias,
                   avg(pickups) AS mean_pickups, count(*) AS hours
            FROM ({joined}) GROUP BY station_id
        """).df()
    if daily.empty:
        return None
    daily["date_local"] = pd.to_datetime(daily["date_local"]).dt.date
    per_station["station_id"] = per_station["station_id"].astype(str)
    return daily, per_station


def build_bike_flows(cur_df: pd.DataFrame, next_pred: pd.Series, max_flows: int = 10) -> list[dict]:
    """Pairs for the bike illustration: stations whose forecast drops in the next hour -> nearby stations where it rises.

    This is only a picture of the change in demand, not real trips.
    """
    df = cur_df[["station_id", "lat", "lon"]].copy()
    df["delta"] = next_pred.to_numpy() - cur_df["prediction"].to_numpy()
    df = df.dropna(subset=["delta"])
    origins = df[df["delta"] <= -0.5].sort_values("delta").head(max_flows * 3)
    dests = df[df["delta"] >= 0.5].sort_values("delta", ascending=False).head(max_flows)

    flows, used = [], set()
    for d in dests.itertuples():
        cand = origins[~origins["station_id"].isin(used)]
        if cand.empty:
            break
        # rough distance in degrees, longitude scaled for New York's latitude
        dist = np.hypot(cand["lat"] - d.lat, (cand["lon"] - d.lon) * 0.76)
        ok = dist[(dist > 0.004) & (dist < 0.035)]  # about 0.4 to 4 km
        if ok.empty:
            continue
        o = cand.loc[ok.idxmin()]
        used.add(o["station_id"])
        flows.append({"lonA": round(float(o["lon"]), 5), "latA": round(float(o["lat"]), 5),
                      "lonB": round(float(d.lon), 5), "latB": round(float(d.lat), 5)})
        if len(flows) >= max_flows:
            break
    return flows


def _bike_svg(mirror: bool) -> str:
    # side view of a bike, light wheels so it is visible on the dark map
    flip = ' transform="translate(48,0) scale(-1,1)"' if mirror else ""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="32" viewBox="0 0 48 32">'
        f"<g{flip}>"
        '<circle cx="11" cy="21" r="8" fill="none" stroke="#f8fafc" stroke-width="2.5"/>'
        '<circle cx="37" cy="21" r="8" fill="none" stroke="#f8fafc" stroke-width="2.5"/>'
        '<path d="M11 21 L19 9 L33 9 L37 21 M19 9 L24 21 L11 21 M24 21 L33 9 M17 6 L22 6 M33 9 L31 4 L35 4" '
        'fill="none" stroke="#f97316" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        "</g></svg>"
    )
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


MAP_TEMPLATE = Path(__file__).with_name("map_component.html")
DECK_GL_URL = "https://unpkg.com/deck.gl@8.9.33/dist.min.js"
MAPLIBRE_URL = "https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.js"
MAPLIBRE_CSS = "https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.css"
MAP_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"


def render_map(
    map_stations: pd.DataFrame,
    day_df: pd.DataFrame,
    available_hours: list[int],
    start_hour: int,
    show_flows: bool,
    show_points: bool,
    zoom: float,
    height: int = 660,
) -> None:
    """Map with an hour slider and play button; the animation runs in the browser."""
    if day_df.empty or map_stations.empty:
        st.info("No mapped forecast stations for this day and borough.")
        return
    st_df = map_stations[["station_id", "station_name", "lat", "lon"]].reset_index(drop=True)

    pred = day_df.pivot_table(index="station_id", columns="local_hour", values="prediction", aggfunc="first")
    act = day_df.pivot_table(index="station_id", columns="local_hour", values="pickups", aggfunc="first")
    pred = pred.reindex(index=st_df["station_id"], columns=available_hours)
    act = act.reindex(index=st_df["station_id"], columns=available_hours)

    weights, actuals, flows = [], [], []
    for idx, h in enumerate(available_hours):
        w = pred[h].fillna(0.0).round(2)
        weights.append(w.tolist())
        actuals.append([None if pd.isna(v) else int(v) for v in act[h]])
        hour_flows = []
        if show_flows:
            # during hour h the bikes ride towards the stations that get busier in the next hour
            nxt = available_hours[min(idx + 1, len(available_hours) - 1)]
            hour_flows = build_bike_flows(st_df.assign(prediction=pred[h].to_numpy()), pred[nxt])
        flows.append(hour_flows)

    observed = day_df["pickups"].notna()
    comparison = day_df.loc[observed].groupby("local_hour")[["prediction", "pickups"]].sum()
    hourly_forecast = day_df.groupby("local_hour")["prediction"].sum()
    hourly_comparison = comparison.reindex(available_hours)
    payload = {
        "st": [[round(r.lon, 5), round(r.lat, 5), str(r.station_name)] for r in st_df.itertuples()],
        "hours": [f"{h:02d}:00" for h in available_hours],
        "w": weights,
        "a": actuals,
        "totals": [None if pd.isna(v) else float(v) for v in hourly_forecast.reindex(available_hours)],
        "observedForecast": [None if pd.isna(v) else float(v) for v in hourly_comparison["prediction"]],
        "observedTotal": [None if pd.isna(v) else float(v) for v in hourly_comparison["pickups"]],
        "flows": flows,
        "startIdx": available_hours.index(start_hour),
        "center": [float(st_df["lat"].mean()), float(st_df["lon"].mean())],
        "zoom": zoom,
        "showFlows": show_flows,
        "showPoints": show_points,
        "mapStyle": MAP_STYLE,
        "bikeRight": _bike_svg(mirror=False),
        "bikeLeft": _bike_svg(mirror=True),
    }
    html = (
        MAP_TEMPLATE.read_text(encoding="utf-8")
        .replace("__DECK_SRC__", DECK_GL_URL)
        .replace("__MAPLIBRE_SRC__", MAPLIBRE_URL)
        .replace("__MAPLIBRE_CSS__", MAPLIBRE_CSS)
        .replace("__HEIGHT__", str(height))
        .replace("__PAYLOAD__", json.dumps(payload, allow_nan=False).replace("<", "\\u003c"))
    )
    components.html(html, height=height + 6)


@st.cache_data
def load_shap() -> pd.DataFrame | None:
    path = config.REPORTS_DIR / "results" / "shap_importance.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_station_osm() -> pd.DataFrame | None:
    path = config.PROCESSED_DIR / "station_osm.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["station_id"] = df["station_id"].astype(str)
    return df


def render_shap_section() -> None:
    st.divider()
    st.markdown("**Which inputs does the model rely on most? (SHAP)**")
    table = load_shap()
    if table is None:
        st.info("SHAP values are not computed yet. Run `uv run python -m pedalpulse.explain` once (needs the saved model).")
        return
    meta = table.iloc[0]
    by_group = table.groupby("group")["share"].sum().sort_values(ascending=False)
    c_text, c_fig = st.columns([1.0, 1.6])
    with c_text:
        st.markdown(
            f"SHAP splits every forecast into the contributions of the features. Model `{meta['model']}`, "
            f"{int(meta['rows']):,} random station-hours from {meta['start']} to {meta['end']}."
        )
        st.dataframe(
            by_group.rename("Share of total |SHAP|").reset_index().rename(columns={"group": "Feature group"}),
            width="stretch", hide_index=True,
            column_config={"Share of total |SHAP|": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)},
        )
        st.caption(
            "The model has a Poisson objective, so SHAP values are on the log scale: +0.3 means the feature "
            "multiplies the forecast by about 1.35. SHAP shows what the model uses, not what causes demand."
        )
    with c_fig:
        fig = config.FIGURES_DIR / "15_shap_importance.png"
        if fig.exists():
            st.image(str(fig))
    dep = config.FIGURES_DIR / "16_shap_dependence.png"
    if dep.exists():
        st.image(str(dep))


def render_method_tab(pred_file: str, info: dict) -> None:
    mode = info["data_mode"]
    fold = info["fold"]
    first_day, last_day = info["dates"][0], info["dates"][-1]

    with st.container():
        c_info, c_bench = st.columns([1.6, 1.0])
        with c_info:
            st.markdown(
                f"""
                **What does this dashboard show?**
                * **Target:** hourly bike departures (`pickups`) per station for the {info["n_stations"]:,} stations of the frozen cohort (not the number of bikes at the dock).
                * **Forecast origin (assumption E1):** the forecast for local day $D$ is made at **00:00 NYC local time** (`origin_utc`) and only uses information known at that time (see `docs/data_contract.md`).
                * **Forecasts:** `{info["model_version"]}`, mode **{MODE_LABELS.get(mode, mode)}**{f" on fold `{fold}`" if fold else ""}, {first_day} to {last_day}. All forecasts are historical backtests, nothing here is live.
                * **Actuals:** `pickups` and `status` from the station-hour tables (`data-v2`). Only hours with `status = observed` count for errors; `inactive` and `dst_repeat` hours are left out.
                * **7-day baseline:** pickups at the same local hour one week earlier.
                """
            )
        with c_bench:
            if mode == "dummy":
                st.info("No error metrics for dummy forecasts.")
                return
            with st.spinner("Computing errors for the whole forecast file..."):
                m = compute_file_metrics(pred_file, fold)
            if m is None:
                st.info("Actuals for this period are not downloaded (`data/release/`), so no error metrics.")
                return
            improvement_pct = (1.0 - m["mae_common"] / m["base_mae"]) * 100.0 if m["base_mae"] else 0.0
            st.markdown(f"**Errors over the whole period** (MAE {improvement_pct:.1f} % lower than the baseline)")
            bench_df = pd.DataFrame(
                [
                    {
                        "Forecast": info["model_version"],
                        "Rows": f"{m['n']:,}",
                        "MAE": f"{m['mae']:.3f}",
                        "RMSE": f"{m['rmse']:.3f}",
                        "Bias": f"{m['bias']:+.3f}",
                        "WAPE": f"{m['wape']:.3f}",
                    },
                    {
                        "Forecast": "7-day baseline",
                        "Rows": f"{m['n_common']:,}",
                        "MAE": f"{m['base_mae']:.3f}",
                        "RMSE": f"{m['base_rmse']:.3f}",
                        "Bias": f"{m['base_bias']:+.3f}",
                        "WAPE": f"{m['base_wape']:.3f}",
                    },
                ]
            )
            st.dataframe(bench_df, width="stretch", hide_index=True)
            st.caption(
                f"The % compares both on the {m['n_common']:,} hours where the baseline exists "
                f"(model MAE there: {m['mae_common']:.3f})."
            )


def render_citywide_day_curve(day_df: pd.DataFrame, selected_date: date, selected_borough: str) -> None:
    if day_df.empty:
        return
    hourly = day_df.groupby("local_hour").agg(
        forecast=("prediction", "sum"),
        actual=("pickups", lambda s: s.sum() if s.notna().any() else np.nan),
        baseline=("baseline_prediction", lambda s: s.sum() if s.notna().any() else np.nan),
    ).reset_index()
    names = {"forecast": "ML forecast", "actual": "Actual", "baseline": "7-day baseline"}
    long_df = hourly.melt(id_vars="local_hour", var_name="series", value_name="trips").dropna()
    long_df["series"] = long_df["series"].map(names)

    chart = (
        alt.Chart(long_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("local_hour:O", title="Hour of day (NYC local time)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("trips:Q", title="Pickups per hour", axis=alt.Axis(format=",.0f", tickCount=5)),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=list(names.values()), range=[FORECAST_COLOR, ACTUAL_COLOR, BASELINE_COLOR]),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.condition(alt.datum.series == "7-day baseline", alt.value([5, 4]), alt.value([0])),
            tooltip=[alt.Tooltip("local_hour:O", title="Hour"), "series", alt.Tooltip("trips:Q", format=",.0f")],
        )
        .properties(height=300)
    )
    st.subheader("How demand changed over the day")
    st.caption(f"{selected_borough} · {selected_date:%d %b %Y}")
    st.altair_chart(chart, width="stretch")


def _open_picked_day() -> None:
    picked = st.session_state["day_strip"]["selection"].get("day_pick", [])
    if picked and picked[0].get("day"):
        st.session_state["selected_date"] = date.fromisoformat(picked[0]["day"])


def render_day_strip(daily: pd.DataFrame, selected_date: date) -> None:
    """MAE per day over the whole period; clicking a bar opens that day."""
    df = daily.assign(day=pd.to_datetime(daily["date_local"]).dt.strftime("%Y-%m-%d"))
    df["selected"] = df["date_local"] == selected_date
    pick = alt.selection_point(name="day_pick", fields=["day"], on="click")
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=0, labelExpr="slice(datum.value, 5)", labelOverlap=True)),
            y=alt.Y("mae:Q", title="MAE"),
            color=alt.condition(alt.datum.selected, alt.value(OVER_COLOR), alt.value("#9eafc3")),
            tooltip=[
                alt.Tooltip("day:O", title="Day"),
                alt.Tooltip("mae:Q", title="MAE", format=".2f"),
                alt.Tooltip("bias:Q", title="Bias", format="+.2f"),
                alt.Tooltip("actual:Q", title="Pickups", format=",.0f"),
            ],
        )
        .add_params(pick)
        .properties(height=110)
    )
    st.caption("Error per day over the whole period – click a bar to open that day")
    st.altair_chart(chart, width="stretch", on_select=_open_picked_day, selection_mode="day_pick", key="day_strip")


def render_notable(
    day_df: pd.DataFrame, daily: pd.DataFrame | None, context_day: pd.DataFrame, selected_date: date, names: dict
) -> None:
    """A few facts computed from the data, no interpretation added."""
    facts = []
    obs = day_df[day_df["pickups"].notna()]
    if not obs.empty:
        hourly = obs.groupby("local_hour").agg(forecast=("prediction", "sum"), actual=("pickups", "sum"))
        hourly["diff"] = hourly["forecast"] - hourly["actual"]
        total_diff = hourly["forecast"].sum() / hourly["actual"].sum() - 1 if hourly["actual"].sum() else np.nan
        if pd.notna(total_diff):
            facts.append(f"Over the whole day the forecast is **{abs(total_diff):.0%}** {'above' if total_diff >= 0 else 'below'} the actual pickups.")
        worst = hourly["diff"].abs().idxmax()
        d = hourly.loc[worst, "diff"]
        facts.append(
            f"Largest miss at **{worst:02d}:00**: forecast {hourly.loc[worst, 'forecast']:,.0f} vs. actual "
            f"{hourly.loc[worst, 'actual']:,.0f} pickups ({'over' if d > 0 else 'under'}estimated by {abs(d):,.0f})."
        )
        st_err = obs.assign(err=(obs["prediction"] - obs["pickups"]).abs()).groupby("station_id")["err"].sum()
        facts.append(
            f"Station with the largest error: **{names.get(st_err.idxmax(), st_err.idxmax())}** "
            f"({st_err.max():.0f} pickups off, summed over the day)."
        )
    if daily is not None and selected_date in set(daily["date_local"]):
        mae = float(daily.loc[daily["date_local"] == selected_date, "mae"].iloc[0])
        rank = int((daily["mae"] > mae).sum()) + 1
        facts.append(f"Day MAE {mae:.2f}: rank **{rank} of {len(daily)}** days (1 = worst), period median {daily['mae'].median():.2f}.")
    if not context_day.empty:
        rain = context_day["precipitation"].sum()
        tmax = context_day["temperature_2m"].max()
        holiday = context_day.loc[context_day["is_holiday"], "holiday_name"].dropna()
        weather = f"Weather forecast for the day: up to {tmax:.0f} °C, {rain:.1f} mm rain in total"
        if len(holiday):
            weather += f", holiday: {holiday.iloc[0]}"
        facts.append(weather + ".")
    if facts:
        with st.container(border=True):
            st.markdown("**What stood out**")
            st.markdown(facts[0])
            if len(facts) > 1:
                with st.expander("More about this day"):
                    st.markdown("\n".join(f"- {fact}" for fact in facts[1:]))


def render_error_map(per_station: pd.DataFrame, stations: pd.DataFrame, fold_label: str) -> None:
    df = stations.merge(per_station, on="station_id").dropna(subset=["lat", "lon"])
    if df.empty:
        st.info("No stations with observed errors and coordinates in this selection.")
        return
    measure = st.radio("Colour by", ["Bias (forecast − actual)", "MAE"], horizontal=True, key="error_measure")
    if measure == "MAE":
        top = max(float(df["mae"].quantile(0.95)), 0.1)
        share = (df["mae"] / top).clip(0, 1)
        df["color"] = [[int(165 + 90 * v), int(180 - 43 * v), int(199 - 130 * v), 225] for v in share]
        legend = f"slate = small error, orange = MAE ≥ {top:.1f}"
    else:
        top = max(float(df["bias"].abs().quantile(0.95)), 0.1)
        share = (df["bias"] / top).clip(-1, 1)
        df["color"] = [
            [int(170 + 85 * v), int(184 - 31 * v), int(201 - 130 * v), 225] if v >= 0
            else [int(170 + 95 * v), int(184 + 3 * v), int(201 - 43 * v), 225]
            for v in share
        ]
        legend = f"blue = forecast too low, orange = forecast too high (scale ±{top:.1f} pickups/h)"
    df["mae_txt"] = df["mae"].map("{:.2f}".format)
    df["bias_txt"] = df["bias"].map("{:+.2f}".format)
    df["mean_txt"] = df["mean_pickups"].map("{:.1f}".format)
    layer = pdk.Layer(
        "ScatterplotLayer", data=df, get_position="[lon, lat]", get_fill_color="color",
        get_radius=60, radius_min_pixels=2.5, radius_max_pixels=9, pickable=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(latitude=float(df["lat"].mean()), longitude=float(df["lon"].mean()), zoom=10.6),
            tooltip={
                "html": "<b>{station_name}</b><br/>MAE {mae_txt} · bias {bias_txt}<br/>mean {mean_txt} pickups/h",
                "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "12px"},
            },
            map_style="dark",
        ),
        height=460,
    )
    st.caption(f"Each dot is one station, errors over all observed hours of {fold_label}. {legend}.")


CLUSTER_COLORS = {
    "Residential (morning peak)": [87, 155, 249],
    "Workplace (evening peak)": [251, 156, 80],
    "Mixed / leisure": [47, 171, 148],
}


@st.cache_data
def load_clusters() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    clusters_path = config.PROCESSED_DIR / "station_clusters.parquet"
    profiles_path = config.PROCESSED_DIR / "station_cluster_profiles.parquet"
    if not (clusters_path.exists() and profiles_path.exists()):
        return None
    clusters = pd.read_parquet(clusters_path)
    clusters["station_id"] = clusters["station_id"].astype(str)
    return clusters, pd.read_parquet(profiles_path)


def render_station_types(stations: pd.DataFrame, per_station: pd.DataFrame | None, period_label: str) -> None:
    loaded = load_clusters()
    if loaded is None:
        st.info("Station types are not computed yet. Run `uv run python -m pedalpulse.clusters` once.")
        return
    clusters, profiles = loaded
    df = stations.merge(clusters, on="station_id")
    st.caption(
        "Stations grouped by the shape of their daily pickup profile (k-means, data up to "
        f"{config.SELECTION_CUTOFF}, so nothing from the forecast period). The groups overlap; "
        "they are a simplification."
    )

    map_col, chart_col = st.columns([1.0, 1.2])
    with map_col:
        geo = df.dropna(subset=["lat", "lon"]).copy()
        geo["color"] = geo["cluster"].map(lambda c: CLUSTER_COLORS[c] + [200])
        st.pydeck_chart(
            pdk.Deck(
                layers=[pdk.Layer("ScatterplotLayer", data=geo, get_position="[lon, lat]", get_fill_color="color",
                                  get_radius=60, radius_min_pixels=2.5, radius_max_pixels=8, pickable=True)],
                initial_view_state=pdk.ViewState(latitude=float(geo["lat"].mean()), longitude=float(geo["lon"].mean()), zoom=10.4),
                tooltip={"html": "<b>{station_name}</b><br/>{cluster}",
                         "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "12px"}},
                map_style="dark",
            ),
            height=430,
        )
    with chart_col:
        prof = profiles.assign(day=np.where(profiles["day_off"], "Weekends and holidays", "Workdays"))
        chart = (
            alt.Chart(prof)
            .mark_line(point=alt.OverlayMarkDef(size=18))
            .encode(
                x=alt.X("hour_local:O", title="Local hour", axis=alt.Axis(labelAngle=0, values=list(range(0, 24, 3)))),
                y=alt.Y("share_pct:Q", title="Share of the day's pickups (%)"),
                color=alt.Color("cluster:N", scale=alt.Scale(
                    domain=list(CLUSTER_COLORS), range=[f"rgb({r},{g},{b})" for r, g, b in CLUSTER_COLORS.values()]
                ), legend=alt.Legend(orient="top", title=None)),
                tooltip=["cluster", "day", alt.Tooltip("hour_local:O", title="Hour"), alt.Tooltip("share_pct:Q", format=".1f")],
            )
            .properties(height=170)
            .facet(row=alt.Row("day:N", title=None, sort=["Workdays", "Weekends and holidays"]))
        )
        st.altair_chart(chart, width="stretch")

    table = df.groupby("cluster").agg(stations=("station_id", "size"), pickups_per_hour=("mean_pickups", "mean"))
    if per_station is not None:
        err = df.merge(per_station, on="station_id", suffixes=("", "_period")).groupby("cluster").agg(
            mae=("mae", "mean"), bias=("bias", "mean"), actual_per_hour=("mean_pickups_period", "mean")
        )
        table = table.join(err)
        table["mae_relative"] = table["mae"] / table["actual_per_hour"]
    st.subheader("Forecast error by station type")
    st.caption(period_label.capitalize())
    st.dataframe(
        table.reset_index(),
        width="stretch",
        hide_index=True,
        column_config={
            "cluster": st.column_config.TextColumn("Station type"),
            "stations": st.column_config.NumberColumn("Stations"),
            "pickups_per_hour": st.column_config.NumberColumn("Pickups/h up to cut-off", format="%.2f"),
            "actual_per_hour": st.column_config.NumberColumn("Pickups/h in period", format="%.2f"),
            "mae": st.column_config.NumberColumn("MAE", format="%.2f"),
            "bias": st.column_config.NumberColumn("Bias", format="%+.2f"),
            "mae_relative": st.column_config.NumberColumn(
                "MAE / pickups", format="%.2f", help="MAE divided by the mean pickups per hour, so busy and quiet groups compare"
            ),
        },
    )


def render_station_detail(
    stations: pd.DataFrame,
    day_df: pd.DataFrame,
    selected_date: date,
    selected_borough: str,
    per_station: pd.DataFrame | None = None,
) -> None:
    day_totals = (
        day_df.groupby("station_id", as_index=False)["prediction"]
        .sum()
        .rename(columns={"prediction": "day_pred_sum"})
    )
    station_choices = stations.merge(day_totals, on="station_id", how="left").sort_values(
        by=["day_pred_sum", "station_name"], ascending=[False, True]
    )

    station_choices["label"] = station_choices.apply(
        lambda r: f"{r['station_name']} · {r['borough']} (ID: {r['station_id']})",
        axis=1,
    )
    label_to_id = dict(zip(station_choices["label"], station_choices["station_id"]))

    ctrl_col1, ctrl_col2 = st.columns([3, 1.2])
    with ctrl_col1:
        selected_label = st.selectbox(
            f"Select Station ({len(station_choices)} stations in selection: {selected_borough})",
            options=station_choices["label"].tolist(),
            index=0,
        )
    has_baseline = "baseline_prediction" in day_df.columns and day_df["baseline_prediction"].notna().any()
    with ctrl_col2:
        st.write("")
        st.write("")
        show_baseline = st.checkbox(
            "Show 7-day baseline",
            value=True,
            disabled=not has_baseline,
        )

    selected_sid = label_to_id[selected_label]
    station_meta = station_choices[station_choices["station_id"] == selected_sid].iloc[0]

    st_day = day_df[day_df["station_id"] == selected_sid].sort_values("local_hour").copy()
    if st_day.empty:
        st.info("No forecast data available for this station on the selected date.")
        return

    st_day["Hour"] = st_day["local_hour"].apply(lambda h: f"{h:02d}:00")
    st_day["error"] = st_day["prediction"] - st_day["pickups"]
    st_day["abs_error"] = st_day["error"].abs()

    observed_df = st_day[st_day["pickups"].notna()]
    missing_hours = int(st_day["status"].isin(["inactive", "dst_repeat"]).sum())

    period = None
    if per_station is not None:
        match = per_station[per_station["station_id"] == selected_sid]
        period = match.iloc[0] if not match.empty else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Forecast this day", f"{st_day['prediction'].sum():.0f} pickups")
    c2.metric("Actual this day", f"{int(observed_df['pickups'].sum())} pickups" if not observed_df.empty else "–")
    c3.metric("MAE this day", f"{observed_df['abs_error'].mean():.2f}" if not observed_df.empty else "–")
    c4.metric("Bias this day", f"{observed_df['error'].mean():+.2f}" if not observed_df.empty else "–")
    c5.metric(
        "MAE whole period",
        f"{period['mae']:.2f}" if period is not None else "–",
        help="Mean absolute error of this station over all observed hours of the forecast file"
        + (f"; bias {period['bias']:+.2f}, mean {period['mean_pickups']:.1f} pickups/h" if period is not None else ""),
    )

    facts = []
    loaded = load_clusters()
    if loaded is not None:
        match = loaded[0][loaded[0]["station_id"] == selected_sid]
        if not match.empty:
            facts.append(f"Station type: {match.iloc[0]['cluster']}")
    osm = load_station_osm()
    if osm is not None:
        match = osm[osm["station_id"] == selected_sid]
        if not match.empty:
            r = match.iloc[0]
            facts.append(
                f"nearest subway entrance {r['subway_dist_m']:.0f} m, {int(r['subway_entrances_500m'])} entrances within 500 m (OpenStreetMap)"
            )
    if facts:
        st.caption(" · ".join(facts))

    if observed_df.empty:
        st.info(
            "No observed actuals for this station on this date (status inactive, or the station-hour file is not downloaded)."
        )
    elif missing_hours > 0:
        st.caption(
            f"Note: {missing_hours} hour(s) on this date are `inactive` or `dst_repeat` and are left out of the errors."
        )

    tab_charts, tab_table = st.tabs(["Hourly Profile & Error", "Hourly Table & CSV Export"])

    with tab_charts:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("**Hourly Profile: Forecast vs. Actual**")
            val_cols = ["prediction", "pickups"]
            label_map = {"prediction": "ML Forecast", "pickups": "Actual"}
            domain = ["ML Forecast", "Actual"]
            colors = [FORECAST_COLOR, ACTUAL_COLOR]

            if show_baseline and has_baseline:
                val_cols.append("baseline_prediction")
                label_map["baseline_prediction"] = "7-Day Baseline"
                domain.append("7-Day Baseline")
                colors.append(BASELINE_COLOR)

            plot_long = st_day[["local_hour", "Hour"] + val_cols].melt(
                id_vars=["local_hour", "Hour"],
                value_vars=val_cols,
                var_name="Series",
                value_name="Trips",
            )
            plot_long["Series"] = plot_long["Series"].map(label_map)

            line_chart = (
                alt.Chart(plot_long)
                .mark_line(point=True)
                .encode(
                    x=alt.X("local_hour:O", title="Hour (NYC local time)",
                            axis=alt.Axis(labelAngle=0, values=list(range(0, 24, 3)))),
                    y=alt.Y("Trips:Q", title="Trips / Hour"),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(domain=domain, range=colors),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    strokeDash=alt.condition(
                        alt.datum.Series == "7-Day Baseline",
                        alt.value([5, 4]),
                        alt.value([0]),
                    ),
                    tooltip=["Hour", "Series", alt.Tooltip("Trips:Q", format=".1f")],
                )
                .properties(height=310)
            )
            st.altair_chart(line_chart, width="stretch")

        with col_right:
            st.markdown("**Hourly Error (Forecast − Actual)**")
            if observed_df.empty:
                st.caption("No error bars because there are no observed actuals.")
            else:
                bars = (
                    alt.Chart(st_day)
                    .mark_bar()
                    .encode(
                        x=alt.X("local_hour:O", title="Hour (NYC local time)",
                            axis=alt.Axis(labelAngle=0, values=list(range(0, 24, 3)))),
                        y=alt.Y("error:Q", title="Error (trips / h)"),
                        color=alt.condition(
                            alt.datum.error >= 0,
                            alt.value(OVER_COLOR),
                            alt.value(UNDER_COLOR),
                        ),
                        tooltip=[
                            "Hour",
                            alt.Tooltip("prediction:Q", title="Forecast", format=".1f"),
                            alt.Tooltip("pickups:Q", title="Actual", format=".0f"),
                            alt.Tooltip("error:Q", title="Error", format="+.1f"),
                            alt.Tooltip("status:N", title="Status"),
                        ],
                    )
                )
                zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#64748b").encode(y="y:Q")
                st.altair_chart((bars + zero_rule).properties(height=310), width="stretch")

    with tab_table:
        export_cols = ["Hour", "prediction", "pickups", "error", "status"]
        rename_cols = {
            "prediction": "ML_Forecast",
            "pickups": "Actual",
            "error": "Error",
            "status": "Status",
        }
        if has_baseline:
            export_cols.insert(2, "baseline_prediction")
            rename_cols["baseline_prediction"] = "Baseline_7d"

        table_df = st_day[export_cols].rename(columns=rename_cols)
        st.dataframe(table_df, width="stretch", hide_index=True)

        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download daily profile as CSV",
            data=csv_bytes,
            file_name=f"pedalpulse_{selected_sid}_{selected_date}.csv",
            mime="text/csv",
        )

    if pd.isna(station_meta["lat"]) or pd.isna(station_meta["lon"]):
        st.caption("Note: This station has no GPS coordinates in the metadata.")


def main() -> None:
    st.html(f"<style>{DASHBOARD_CSS.read_text(encoding='utf-8')}</style>")
    pred_files = list_prediction_files()
    if not pred_files:
        st.error(
            f"No forecast files in `{PREDICTIONS_DIR}`. Put the Parquet files from modelling "
            "(e.g. `lightgbm-v1_validation_f4_all.parquet`) there, see `docs/forecast_contract.md`."
        )
        st.stop()
    try:
        stations = load_stations()
        context_hourly = load_context_hourly()
    except FileNotFoundError as err:
        st.error(f"{err}")
        st.stop()

    # sidebar: what to look at
    st.sidebar.header("Selection")
    pred_file = st.sidebar.selectbox(
        "Forecast file", options=[str(f) for f in pred_files], format_func=lambda f: Path(f).stem
    )
    info = read_file_info(pred_file)
    data_mode = info["data_mode"]
    model_version = info["model_version"]
    if not info["dates"]:
        st.warning("This file contains no pickup forecasts. Choose another forecast file.")
        st.stop()
    if st.session_state.get("selected_date") not in info["dates"]:
        st.session_state["selected_date"] = info["dates"][0]
    selected_date = st.sidebar.selectbox("Day (NYC local time)", info["dates"], key="selected_date")
    borough_options = ["All Boroughs"] + sorted(b for b in stations["borough"].unique() if b != "Unknown")
    selected_borough = st.sidebar.selectbox("Borough", borough_options, key="selected_borough")
    with st.sidebar.expander("Map options"):
        show_points = st.checkbox("Show station points", value=False)
        show_bike_flows = st.checkbox("Show bike animation 🚲", value=False)
    st.sidebar.divider()
    st.sidebar.caption(
        f"Model `{model_version}` · mode `{data_mode}`" + (f" · fold `{info['fold']}`" if info["fold"] else "")
        + f"\n\n{len(stations):,} cohort stations · data `{config.DATA_VERSION}`"
    )

    with st.spinner("Loading forecasts and actuals..."):
        day_df_all = load_forecasts(pred_file, selected_date)
        period = None if data_mode == "dummy" else compute_period_errors(pred_file, info["fold"])
    if day_df_all.empty:
        st.warning("No forecasts for this date.")
        st.stop()
    daily, per_station = period if period is not None else (None, None)

    if selected_borough == "All Boroughs":
        filtered_stations = stations
    else:
        filtered_stations = stations[stations["borough"] == selected_borough]
    day_df = day_df_all[day_df_all["station_id"].isin(set(filtered_stations["station_id"]))]
    available_hours = sorted(day_df_all["local_hour"].unique())
    names = dict(zip(stations["station_id"], stations["station_name"]))

    st.html(
        '<header class="pp-hero">'
        '<p class="pp-brand">PEDALPULSE · NYC CITI BIKE</p>'
        '<h1>New York, hour by hour</h1>'
        f'<p class="pp-context">{escape(selected_date.strftime("%A, %d %B %Y"))} · '
        f'{escape(selected_borough)}</p>'
        '</header>'
    )
    mode_text = {
        "dummy": f"**DUMMY DATA** · `{model_version}` · made-up numbers, not real results",
        "validation": f"**VALIDATION BACKTEST** · `{model_version}` · fold `{info['fold']}` · historical forecasts, not live",
        "test": f"**TEST (final holdout)** · `{model_version}` · historical forecasts, not live",
    }.get(data_mode, f"Mode `{data_mode}`")
    (st.warning if data_mode == "dummy" else st.info)(mode_text)

    origin_local = day_df_all["origin_utc"].iloc[0].tz_convert(LOCAL_TZ)
    st.caption(
        f"Forecast made {origin_local.strftime('%Y-%m-%d %H:%M %Z')}"
    )
    if (day_df_all["status"] == "no_actuals").all():
        st.caption(
            f"Actuals for this day are not downloaded (`{SPLITS[split_for_day(selected_date)]}` "
            "missing in `data/release/`), so only forecasts are shown."
        )

    hours_utc = set(day_df_all["target_start_utc"])
    context_day = context_hourly[context_hourly["hour_utc"].isin(hours_utc)]

    tab_map, tab_station, tab_errors, tab_types, tab_method = st.tabs(
        ["Replay the day", "Explore a station", "Where forecasts miss", "Station patterns", "Model & accuracy"]
    )

    with tab_map:
        forecast_stations = filtered_stations[filtered_stations["station_id"].isin(day_df["station_id"])]
        map_stations = forecast_stations.dropna(subset=["lat", "lon"])
        render_map(
            map_stations,
            day_df,
            available_hours,
            start_hour=min(available_hours, key=lambda hour: abs(hour - 8)),
            show_flows=show_bike_flows,
            show_points=show_points,
            zoom=10.8 if selected_borough == "All Boroughs" else 12.0,
        )
        n_missing = len(forecast_stations) - len(map_stations)
        st.caption(
            "Move the slider or press ▶ in the map to go through the day."
            + (f" {n_missing} stations have no coordinates and are not on the map." if n_missing else "")
        )
        # KPIs for the whole day
        obs = day_df[day_df["pickups"].notna()]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Forecast pickups", f"{day_df['prediction'].sum():,.0f} pickups")
        k2.metric("Observed pickups", f"{obs['pickups'].sum():,.0f} pickups" if not obs.empty else "–")
        k3.metric(
            "Typical miss (MAE)",
            f"{(obs['prediction'] - obs['pickups']).abs().mean():.2f}" if not obs.empty else "–",
            help="Average number of pickups the forecast was off by per station and hour. Uses station-hours with observed counts.",
        )
        k4.metric(
            "Over / under (bias)",
            f"{(obs['prediction'] - obs['pickups']).mean():+.2f}" if not obs.empty else "–",
            help="Mean of forecast − actual; positive means the forecast was too high",
        )
        with st.expander("Top 10 stations by forecast pickups"):
            top_df = (
                day_df.groupby("station_id")
                .agg(prediction=("prediction", "sum"), pickups=("pickups", lambda s: s.sum() if s.notna().any() else np.nan))
                .reset_index()
                .assign(station_name=lambda d: d["station_id"].map(names))
                .sort_values("prediction", ascending=False)
                .head(10)[["station_name", "prediction", "pickups"]]
            )
            st.dataframe(
                top_df,
                width="stretch",
                hide_index=True,
                height=387,
                column_config={
                    "station_name": st.column_config.TextColumn("Station"),
                    "prediction": st.column_config.NumberColumn("Forecast", format="%.0f"),
                    "pickups": st.column_config.NumberColumn("Actual", format="%.0f"),
                },
            )
        render_notable(day_df, daily if selected_borough == "All Boroughs" else None, context_day, selected_date, names)
        render_citywide_day_curve(day_df, selected_date, selected_borough)

    with tab_station:
        st.subheader("How did the forecast track one station?")
        st.caption("Choose a station to compare its hourly forecast, recorded pickups and seven-day baseline.")
        render_station_detail(filtered_stations, day_df, selected_date, selected_borough, per_station)

    with tab_errors:
        st.subheader("Where did the model consistently miss?")
        st.caption("Explore errors across the forecast period. Select a bar in the daily chart to open that date in Replay.")
        if daily is not None:
            render_day_strip(daily, selected_date)
        if per_station is None:
            st.info("No error map without actuals (dummy forecasts or station-hour file not downloaded).")
        else:
            fold_label = f"fold {info['fold']}" if info["fold"] else "the period"
            render_error_map(per_station, filtered_stations, fold_label)

    with tab_types:
        st.subheader("Which stations follow similar demand patterns?")
        st.caption("Compare the share of daily pickups by hour on workdays, weekends and holidays.")
        render_station_types(filtered_stations, per_station, f"fold {info['fold']}" if info["fold"] else "forecast period")

    with tab_method:
        st.subheader("How well does the model forecast demand?")
        st.caption("Compare the model with the seven-day baseline and see which inputs contributed to its predictions.")
        render_method_tab(pred_file, info)
        render_shap_section()


if __name__ == "__main__":
    main()
