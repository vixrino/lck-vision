import pandas as pd


def snapshot(t, positions):
    return pd.DataFrame([
        {"game_time": t, "team": team, "x": x, "y": y}
        for team, x, y in positions
    ])


GROUPED = [("blue", 0.5, 0.5), ("blue", 0.52, 0.5), ("red", 0.55, 0.52), ("red", 0.5, 0.55)]
SPREAD = [("blue", 0.1, 0.9), ("blue", 0.9, 0.9), ("red", 0.1, 0.1), ("red", 0.9, 0.1)]


