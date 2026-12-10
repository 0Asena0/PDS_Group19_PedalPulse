import pandas as pd
import pytest

from pedalpulse.osm import station_distances


def test_distance_to_the_nearest_entrance_in_metres():
    # one degree of latitude is about 111.2 km everywhere, so 0.001 degrees north is about 111 m
    stations = pd.DataFrame({"station_id": ["a", "b"], "lat": [40.75, 41.00], "lng": [-73.99, -73.95]})
    entrances = pd.DataFrame({"lat": [40.751, 40.7505, 40.90], "lon": [-73.99, -73.99, -73.95]})

    out = station_distances(stations, entrances)

    assert out.loc[0, "subway_dist_m"] == pytest.approx(55.6, abs=0.5)
    assert out.loc[0, "subway_entrances_500m"] == 2
    assert out.loc[1, "subway_dist_m"] == pytest.approx(11_119, rel=0.01)
    assert out.loc[1, "subway_entrances_500m"] == 0
    assert list(out["subway_dist_class"].astype(str)) == ["< 100 m", "> 1 km"]
