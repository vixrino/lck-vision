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


