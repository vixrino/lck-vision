import pandas as pd

from lckvision.tracker import smooth


def path_with_outlier():
    xs = [0.10, 0.11, 0.12, 0.90, 0.14, 0.15, 0.16]
    return pd.DataFrame({
        "t": range(len(xs)),
        "team": "blue",
        "role": "jungle",
        "x": xs,
        "y": 0.5,
    })


def test_smooth_drops_single_outlier():
    df = smooth(path_with_outlier())
    assert 0.90 not in df["x"].tolist()
    assert len(df) == 6


