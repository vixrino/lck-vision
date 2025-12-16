import pandas as pd
import pytest

from lckvision import stats


def walk(team, role, xs, y=0.5, start=0):
    return pd.DataFrame({
        "game_time": range(start, start + len(xs)),
        "team": team,
        "role": role,
        "x": xs,
        "y": y,
    })


def test_own_half():
    assert stats.own_half("blue", 0.2, 0.8)
    assert not stats.own_half("blue", 0.8, 0.2)
    assert stats.own_half("red", 0.8, 0.2)


def test_distance_ignores_teleports():
    g = walk("blue", "mid", [0.10, 0.11, 0.12, 0.90, 0.91])
    assert stats.distance_per_minute(g) == pytest.approx(0.03 * 60 / 3)


def test_nearest_lane():
    assert stats.nearest_lane(0.05, 0.5) == "top"
    assert stats.nearest_lane(0.5, 0.5) == "mid"
    assert stats.nearest_lane(0.6, 0.95) == "bot"
    assert stats.nearest_lane(0.25, 0.45) is None
    assert stats.nearest_lane(0.05, 0.95) is None


def test_jungle_presence():
    df = pd.concat([
        walk("blue", "jungle", [0.05] * 5 + [0.3] * 5, y=0.5),
        walk("red", "jungle", [0.5] * 10, y=0.5),
    ])
    table = stats.jungle_presence(df)
    assert table.loc["blue", "top"] == 50
    assert table.loc["red", "mid"] == 100


def test_player_stats_has_every_player():
    df = walk("blue", "mid", [0.1, 0.12, 0.14])
    table = stats.player_stats(df)
    assert len(table) == 10
    assert table.set_index(["team", "role"]).loc[("blue", "mid"), "seen"] == 100
