import pandas as pd


def walk(team, role, xs, y=0.5, start=0):
    return pd.DataFrame({
        "game_time": range(start, start + len(xs)),
        "team": team,
        "role": role,
        "x": xs,
        "y": y,
    })


