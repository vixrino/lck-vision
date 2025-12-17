import numpy as np
import pandas as pd

from lckvision import report
from lckvision.fights import Fight, describe
from lckvision.portraits import PLAYERS


def fake_tracks(seconds=300):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(seconds):
        for team, role in PLAYERS[:-1]:
            x, y = rng.random(2)
            rows.append({"t": t, "game_time": t, "team": team, "role": role, "x": x, "y": y})
    return pd.DataFrame(rows)


def test_report_writes_every_file(tmp_path):
    background = np.full((178, 176, 3), 90, np.uint8)
    report.build(fake_tracks(), tmp_path, background)
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {
        "heatmaps_players.png", "heatmaps_teams.png", "jungle_paths.png",
        "heatmaps_phases.png", "zones.png", "jungle_presence.png",
        "players.csv", "fights.png", "fights.csv", "summary.json",
    }


def test_describe_formats_time():
    assert describe([Fight(125, 135, 0.5, 0.5, 6)])[0]["start"] == "02:05"
