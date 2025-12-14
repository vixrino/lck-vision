import pandas as pd
import pytest

from lckvision.minimap import Detection
from lckvision.tracker import add_game_time, fill_gaps, smooth, to_rows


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


def test_fill_gaps_only_fills_short_holes():
    df = pd.DataFrame({
        "t": [0, 1, 3, 4, 20, 0, 1, 2, 3, 4, 20],
        "game_time": [0, 1, 3, 4, 20, 0, 1, 2, 3, 4, 20],
        "team": ["blue"] * 5 + ["red"] * 6,
        "role": "mid",
        "x": [0.1, 0.2, 0.4, 0.5, 0.9] + [0.5] * 6,
        "y": 0.5,
        "score": 0.9,
    })
    out = fill_gaps(df)
    blue = out[out.team == "blue"].set_index("t")
    assert blue.loc[2, "x"] == pytest.approx(0.3)
    assert pd.isna(blue.loc[2, "score"])
    assert 10 not in blue.index
    assert len(out[out.team == "red"]) == 6
