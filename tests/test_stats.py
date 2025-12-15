import pandas as pd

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


