import pandas as pd


def snapshot(t, positions):
    return pd.DataFrame([
        {"game_time": t, "team": team, "x": x, "y": y}
        for team, x, y in positions
    ])


