import numpy as np
import pandas as pd

from pedalpulse.clusters import name_clusters


def _profile(am: float, pm: float, off: float) -> list[float]:
    hours = np.arange(24)
    work = 1 + am * np.exp(-0.5 * ((hours - 8) / 1.2) ** 2) + pm * np.exp(-0.5 * ((hours - 17) / 1.5) ** 2)
    weekend = off * (1 + 4 * np.exp(-0.5 * ((hours - 14) / 3) ** 2))
    return list(work) + list(weekend)


def test_cluster_names_follow_the_profile_shape():
    columns = pd.MultiIndex.from_product([[False, True], range(24)], names=["day_off", "hour_local"])
    rows = [_profile(10, 3, 1.0), _profile(9, 3, 1.1), _profile(2, 12, 0.3), _profile(1, 11, 0.4), _profile(3, 4, 1.2), _profile(2, 4, 1.3)]
    profiles = pd.DataFrame(rows, columns=columns)
    labels = np.array([0, 0, 1, 1, 2, 2])

    names = name_clusters(profiles, labels)

    assert names[0] == "Residential (morning peak)"
    assert names[1] == "Workplace (evening peak)"
    assert names[2] == "Mixed / leisure"
