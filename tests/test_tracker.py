import pandas as pd

from lckvision.minimap import Detection
from lckvision.tracker import add_game_time, smooth, to_rows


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


def test_game_time():
    df = add_game_time(path_with_outlier(), game_start=2)
    assert df["game_time"].tolist()[:3] == [-2, -1, 0]
    assert add_game_time(path_with_outlier())["game_time"].iloc[0] == 0


def test_smooth_empty():
    assert smooth(pd.DataFrame(columns=["t", "team", "role", "x", "y"])).empty


def test_rows_have_team_and_role():
    rows = to_rows([Detection(7, 0.5, 0.25, 0.9)])
    assert rows == [{"team": "red", "role": "mid", "x": 0.5, "y": 0.25, "score": 0.9}]


