import numpy as np


EARLY = 14 * 60
LANES = ["top", "mid", "bot"]


def own_half(team, x, y):
    return np.where(team == "blue", y > x, y < x)


def distance_per_minute(g, max_gap=3, max_speed=0.06):
    g = g.sort_values("game_time")
    dt = g["game_time"].diff()
    step = np.hypot(g["x"].diff(), g["y"].diff())
    ok = (dt <= max_gap) & (step <= max_speed * dt)
    minutes = dt[ok].sum() / 60
    return step[ok].sum() / minutes if minutes > 0 else 0.0


