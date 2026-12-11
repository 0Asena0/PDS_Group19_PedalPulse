import pandas as pd
import pytest

from pedalpulse import config
from pedalpulse.dataset import load_station_hours, release_path
from pedalpulse.experiments import with_observed_weather
from pedalpulse.features import WEATHER_FEATURES, build_features


@pytest.mark.skipif(not (config.RELEASE_DIR / "dev_sample_manhattan_2024_summer.parquet").exists(),
                    reason="release not downloaded")
def test_observed_weather_only_swaps_the_weather():
    df = build_features(load_station_hours("sample"), pd.read_parquet(release_path("stations.parquet")))
    out = with_observed_weather(df)
    # Same rows in the same order, and every other column untouched.
    assert out.index.equals(df.index) and list(out.columns) == list(df.columns)
    others = [c for c in df.columns if c not in WEATHER_FEATURES]
    pd.testing.assert_frame_equal(out[others], df[others])
    # The weather now comes from ERA5: complete, and different from the forecast.
    assert out[WEATHER_FEATURES].notna().all().all()
    assert (out["temperature_2m"] != df["temperature_2m"]).mean() > 0.5
    # One hour checked by hand against the release file.
    observed = pd.read_parquet(release_path("weather_observed.parquet")).set_index("hour_utc")
    row = out.iloc[1000]
    assert row["precipitation"] == observed.loc[row["hour_utc"], "precipitation"]
