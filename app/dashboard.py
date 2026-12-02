import json
import sys
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import altair as alt
import duckdb
import numpy as np
import pandas as pd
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
LOCAL_TZ = config.TIMEZONE
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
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
    return sorted(PREDICTIONS_DIR.glob("*.parquet"))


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


def render_map(
    map_stations: pd.DataFrame,
    day_df: pd.DataFrame,
    available_hours: list[int],
    start_hour: int,
    show_flows: bool,
    show_points: bool,
    zoom: float,
    height: int = 520,
) -> None:
    """Map with an hour slider and play button; the animation runs in the browser."""
    if map_stations.empty:
        st.info("No stations with coordinates in this selection.")
        return
    st_df = map_stations[["station_id", "station_name", "lat", "lon"]].reset_index(drop=True)

    pred = day_df.pivot_table(index="station_id", columns="local_hour", values="prediction", aggfunc="first")
    act = day_df.pivot_table(index="station_id", columns="local_hour", values="pickups", aggfunc="first")
    pred = pred.reindex(index=st_df["station_id"], columns=available_hours)
    act = act.reindex(index=st_df["station_id"], columns=available_hours)

    weights, actuals, totals, flows = [], [], [], []
    for idx, h in enumerate(available_hours):
        w = pred[h].fillna(0.0).round(2)
        weights.append(w.tolist())
        actuals.append([None if pd.isna(v) else int(v) for v in act[h]])
        totals.append(round(float(w.sum())))
        hour_flows = []
        if show_flows:
            # during hour h the bikes ride towards the stations that get busier in the next hour
            nxt = available_hours[min(idx + 1, len(available_hours) - 1)]
            hour_flows = build_bike_flows(st_df.assign(prediction=pred[h].to_numpy()), pred[nxt])
        flows.append(hour_flows)

    payload = {
        "st": [[round(r.lon, 5), round(r.lat, 5), str(r.station_name)] for r in st_df.itertuples()],
        "hours": [f"{h:02d}:00" for h in available_hours],
        "w": weights,
        "a": actuals,
        "totals": totals,
        "flows": flows,
        "startIdx": available_hours.index(start_hour),
        "center": [float(st_df["lat"].mean()), float(st_df["lon"].mean())],
        "zoom": zoom,
        "showFlows": show_flows,
        "showPoints": show_points,
        "bikeRight": _bike_svg(mirror=False),
        "bikeLeft": _bike_svg(mirror=True),
    }
    html = (
        MAP_TEMPLATE.read_text(encoding="utf-8")
        .replace("__DECK_SRC__", DECK_GL_URL)
        .replace("__HEIGHT__", str(height))
        .replace("__PAYLOAD__", json.dumps(payload))
    )
    components.html(html, height=height + 6)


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
            st.dataframe(bench_df, use_container_width=True, hide_index=True)
            st.caption(
                f"The % compares both on the {m['n_common']:,} hours where the baseline exists "
                f"(model MAE there: {m['mae_common']:.3f})."
            )


def render_citywide_day_curve(
    day_df: pd.DataFrame,
    selected_date: object,
    selected_hour: int,
    selected_borough: str,
) -> None:
    if day_df.empty:
        return

    hourly = (
        day_df.groupby("local_hour", as_index=False)
        .agg(
            ML_Forecast=("prediction", "sum"),
            Actual=("pickups", lambda s: s.sum() if s.notna().any() else np.nan),
            Baseline_7d=("baseline_prediction", "sum")
            if "baseline_prediction" in day_df.columns
            else ("prediction", lambda _: np.nan),
        )
        .sort_values("local_hour")
    )
    hourly["Hour"] = hourly["local_hour"].apply(lambda h: f"{h:02d}:00")

    val_cols = ["ML_Forecast"]
    label_map = {"ML_Forecast": "ML Forecast", "Actual": "Actual", "Baseline_7d": "7-Day Baseline"}
    domain = ["ML Forecast"]
    colors = ["#2563eb"]

    if hourly["Actual"].notna().any():
        val_cols.append("Actual")
        domain.append("Actual")
        colors.append("#16a34a")
    if hourly["Baseline_7d"].notna().any():
        val_cols.append("Baseline_7d")
        domain.append("7-Day Baseline")
        colors.append("#94a3b8")

    long_df = hourly[["local_hour", "Hour"] + val_cols].melt(
        id_vars=["local_hour", "Hour"],
        value_vars=val_cols,
        var_name="Series",
        value_name="Trips",
    )
    long_df["Series"] = long_df["Series"].map(label_map)

    lines = (
        alt.Chart(long_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("local_hour:O", title="Hour of Day (NYC Local Time)"),
            y=alt.Y("Trips:Q", title="Total Trips / Hour"),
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
            tooltip=["Hour", "Series", alt.Tooltip("Trips:Q", format=",.0f")],
        )
    )

    cursor_df = pd.DataFrame({"local_hour": [selected_hour], "label": [f"{selected_hour:02d}:00"]})
    cursor_rule = (
        alt.Chart(cursor_df)
        .mark_rule(color="#ef4444", strokeWidth=2.5, strokeDash=[4, 3])
        .encode(x=alt.X("local_hour:O"))
    )

    with st.container(border=True):
        st.markdown(f"**24-Hour Demand Curve – {selected_borough} ({selected_date})**")
        st.altair_chart((lines + cursor_rule).properties(height=185), use_container_width=True)


def render_station_detail(
    stations: pd.DataFrame,
    day_df: pd.DataFrame,
    selected_date: object,
    selected_borough: str,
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

    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric("Daily Forecast", f"{st_day['prediction'].sum():.1f} trips")
    with c2.container(border=True):
        if not observed_df.empty:
            st.metric("Daily Actual", f"{int(observed_df['pickups'].sum())} trips")
        else:
            st.metric("Daily Actual", "n/a")
    with c3.container(border=True):
        st.metric(
            "MAE (Avg Error/h)",
            f"{observed_df['abs_error'].mean():.2f}" if not observed_df.empty else "–",
        )
    with c4.container(border=True):
        st.metric(
            "Bias (Forecast − Actual)",
            f"{observed_df['error'].mean():+.2f}" if not observed_df.empty else "–",
        )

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
            colors = ["#2563eb", "#16a34a"]

            if show_baseline and has_baseline:
                val_cols.append("baseline_prediction")
                label_map["baseline_prediction"] = "7-Day Baseline"
                domain.append("7-Day Baseline")
                colors.append("#94a3b8")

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
                    x=alt.X("local_hour:O", title="Hour (NYC Local Time)"),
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
            st.altair_chart(line_chart, use_container_width=True)

        with col_right:
            st.markdown("**Hourly Error (Forecast − Actual)**")
            if observed_df.empty:
                st.caption("No error bars because there are no observed actuals.")
            else:
                bars = (
                    alt.Chart(st_day)
                    .mark_bar()
                    .encode(
                        x=alt.X("local_hour:O", title="Hour (NYC Local Time)"),
                        y=alt.Y("error:Q", title="Error (trips / h)"),
                        color=alt.condition(
                            alt.datum.error >= 0,
                            alt.value("#f97316"),
                            alt.value("#0ea5e9"),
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
                st.altair_chart((bars + zero_rule).properties(height=310), use_container_width=True)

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
        st.dataframe(table_df, use_container_width=True, hide_index=True)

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
        "Forecast file",
        options=[str(f) for f in pred_files],
        format_func=lambda f: Path(f).stem,
    )
    info = read_file_info(pred_file)
    data_mode = info["data_mode"]
    model_version = info["model_version"]

    selected_date = st.sidebar.selectbox("Day (NYC local time)", info["dates"], index=0)
    with st.spinner("Loading forecasts and actuals..."):
        day_df_all = load_forecasts(pred_file, selected_date)
    if day_df_all.empty:
        st.warning("No forecasts for this date.")
        st.stop()
    available_hours = sorted(day_df_all["local_hour"].unique())

    selected_hour = st.sidebar.select_slider(
        "Hour",
        options=available_hours,
        value=available_hours[min(8, len(available_hours) - 1)],
        format_func=lambda h: f"{h:02d}:00",
    )
    borough_options = ["All Boroughs"] + sorted(b for b in stations["borough"].unique() if b != "Unknown")
    selected_borough = st.sidebar.selectbox("Borough", borough_options, index=0)

    with st.sidebar.expander("Map options"):
        show_points = st.checkbox("Show station points", value=False)
        show_bike_flows = st.checkbox("Show bike animation 🚲", value=True)

    st.sidebar.divider()
    st.sidebar.caption(
        f"Model `{model_version}` · mode `{data_mode}`" + (f" · fold `{info['fold']}`" if info["fold"] else "")
        + f"\n\n{len(stations):,} cohort stations · data `{config.DATA_VERSION}`"
    )

    if selected_borough == "All Boroughs":
        filtered_stations = stations
    else:
        filtered_stations = stations[stations["borough"] == selected_borough]
    day_df = day_df_all[day_df_all["station_id"].isin(set(filtered_stations["station_id"]))]
    hour_df = day_df[day_df["local_hour"] == selected_hour]

    # header
    st.title("PedalPulse – Hourly Citi Bike Demand")
    mode_text = {
        "dummy": f"**DUMMY DATA** · `{model_version}` · made-up numbers, not real results",
        "validation": f"**VALIDATION BACKTEST** · `{model_version}` · fold `{info['fold']}` · historical forecasts, not live",
        "test": f"**TEST (final holdout)** · `{model_version}` · historical forecasts, not live",
    }.get(data_mode, f"Mode `{data_mode}`")
    (st.warning if data_mode == "dummy" else st.info)(mode_text)

    target_utc = hour_df["target_start_utc"].iloc[0]
    target_local = target_utc.tz_convert(LOCAL_TZ)
    origin_local = hour_df["origin_utc"].iloc[0].tz_convert(LOCAL_TZ)
    context = [f"{WEEKDAYS_EN[target_local.weekday()]}, {target_local.strftime('%Y-%m-%d %H:%M %Z')}"]
    ctx = context_hourly[context_hourly["hour_utc"] == target_utc]
    if not ctx.empty:
        row = ctx.iloc[0]
        if bool(row["is_holiday"]) and pd.notna(row["holiday_name"]):
            context.append(str(row["holiday_name"]))
        if pd.notna(row["temperature_2m"]):
            context.append(
                f"weather forecast {row['temperature_2m']:.0f} °C, {row['precipitation']:.1f} mm, "
                f"{row['wind_speed_10m']:.0f} km/h wind"
            )
    context.append(f"forecast made {origin_local.strftime('%Y-%m-%d %H:%M')}")
    st.caption(" · ".join(context))
    if (day_df_all["status"] == "no_actuals").all():
        st.caption(
            f"Actuals for this day are not downloaded (`{SPLITS[split_for_day(selected_date)]}` "
            "missing in `data/release/`), so only forecasts are shown."
        )

    # KPIs for the selected hour
    obs_hour = hour_df[hour_df["pickups"].notna()]
    total_pred = float(hour_df["prediction"].sum())
    total_actual = float(obs_hour["pickups"].sum()) if not obs_hour.empty else None
    hour_mae = float((obs_hour["prediction"] - obs_hour["pickups"]).abs().mean()) if not obs_hour.empty else None
    day_obs = day_df[day_df["pickups"].notna()]
    day_mae = float((day_obs["prediction"] - day_obs["pickups"]).abs().mean()) if not day_obs.empty else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Forecast at {selected_hour:02d}:00", f"{total_pred:,.0f} trips")
    k2.metric(f"Actual at {selected_hour:02d}:00", f"{total_actual:,.0f} trips" if total_actual is not None else "–")
    k3.metric("MAE this hour", f"{hour_mae:.2f}" if hour_mae is not None else "–", help="Mean absolute error per station")
    k4.metric("MAE whole day", f"{day_mae:.2f}" if day_mae is not None else "–", help="Mean absolute error per station and hour")

    tab_map, tab_station, tab_method = st.tabs(["🗺️ Map", "📍 Station profile", "ℹ️ Accuracy & method"])

    with tab_map:
        map_col, top_col = st.columns([2.0, 1.15])
        with map_col:
            map_stations = filtered_stations.dropna(subset=["lat", "lon"])
            render_map(
                map_stations,
                day_df,
                available_hours,
                start_hour=selected_hour,
                show_flows=show_bike_flows,
                show_points=show_points,
                zoom=10.8 if selected_borough == "All Boroughs" else 12.0,
            )
            n_missing = len(filtered_stations) - len(map_stations)
            st.caption(
                "Press ▶ in the map to play the day. The numbers above and the table follow the hour in the sidebar."
                + (f" {n_missing} stations have no coordinates and are not on the map." if n_missing else "")
            )
        with top_col:
            st.markdown(f"**Top 10 stations at {selected_hour:02d}:00**")
            top_df = (
                hour_df.merge(filtered_stations[["station_id", "station_name"]], on="station_id")
                [["station_name", "prediction", "pickups"]]
                .sort_values("prediction", ascending=False)
                .head(10)
            )
            st.dataframe(
                top_df,
                use_container_width=True,
                hide_index=True,
                height=387,
                column_config={
                    "station_name": st.column_config.TextColumn("Station"),
                    "prediction": st.column_config.NumberColumn("Forecast", format="%.1f", width="small"),
                    "pickups": st.column_config.NumberColumn("Actual", format="%d", width="small"),
                },
            )
        render_citywide_day_curve(day_df, selected_date, selected_hour, selected_borough)

    with tab_station:
        render_station_detail(filtered_stations, day_df, selected_date, selected_borough)

    with tab_method:
        render_method_tab(pred_file, info)


if __name__ == "__main__":
    main()
