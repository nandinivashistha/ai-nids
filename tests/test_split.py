import numpy as np
import pandas as pd

from nids.data.split import temporal_split


def _toy():
    rng = np.random.default_rng(0)
    rows = []
    for day in ["Monday", "Tuesday"]:
        ts = pd.Timestamp("2017-07-03") + pd.to_timedelta(
            np.sort(rng.integers(0, 9 * 3600, 2000)), unit="s")
        rows.append(pd.DataFrame({"day": day, "Timestamp": ts, "x": rng.random(2000)}))
    return pd.concat(rows, ignore_index=True)


def test_train_strictly_before_test_per_day():
    train, test = temporal_split(_toy(), test_frac=0.3, gap="5min")
    for day in train["day"].unique():
        assert train[train.day == day]["Timestamp"].max() < test[test.day == day]["Timestamp"].min()


def test_no_row_in_both_sets():
    train, test = temporal_split(_toy())
    assert set(train.index).isdisjoint(test.index)