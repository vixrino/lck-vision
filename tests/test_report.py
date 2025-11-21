import numpy as np
import pandas as pd

from lckvision.portraits import PLAYERS


def fake_tracks(seconds=300):
    rng = np.random.default_rng(0)
    rows = []
    for t in range(seconds):
        for team, role in PLAYERS[:-1]:
            x, y = rng.random(2)
            rows.append({"t": t, "game_time": t, "team": team, "role": role, "x": x, "y": y})
    return pd.DataFrame(rows)


