import numpy as np


EARLY = 14 * 60
LANES = ["top", "mid", "bot"]


def own_half(team, x, y):
    return np.where(team == "blue", y > x, y < x)


