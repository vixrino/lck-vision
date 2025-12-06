import pandas as pd

from lckvision.fights import detect, fight_at


def snapshot(t, positions):
    return pd.DataFrame([
        {"game_time": t, "team": team, "x": x, "y": y}
        for team, x, y in positions
    ])


GROUPED = [("blue", 0.5, 0.5), ("blue", 0.52, 0.5), ("red", 0.55, 0.52), ("red", 0.5, 0.55)]
SPREAD = [("blue", 0.1, 0.9), ("blue", 0.9, 0.9), ("red", 0.1, 0.1), ("red", 0.9, 0.1)]


def test_fight_needs_both_teams():
    assert fight_at(snapshot(0, GROUPED)) is not None
    assert fight_at(snapshot(0, SPREAD)) is None
    one_team = [("blue", 0.5, 0.5)] * 4
    assert fight_at(snapshot(0, one_team)) is None


def test_detect_merges_consecutive_seconds():
    df = pd.concat(
        [snapshot(t, GROUPED) for t in range(100, 110)]
        + [snapshot(t, SPREAD) for t in range(110, 130)]
        + [snapshot(t, GROUPED) for t in range(130, 132)]
    )
    found = detect(df)
    assert len(found) == 1
    assert found[0].start == 100
    assert found[0].end == 109


