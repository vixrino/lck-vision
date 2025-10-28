from dataclasses import dataclass

import numpy as np


@dataclass
class Fight:
    start: float
    end: float
    x: float
    y: float
    size: int

    @property
    def duration(self):
        return self.end - self.start


def fight_at(snapshot, radius=0.12, min_players=4):
    pos = snapshot[["x", "y"]].to_numpy()
    teams = snapshot["team"].to_numpy()
    best = None
    for p in pos:
        near = np.hypot(*(pos - p).T) < radius
        blue, red = (teams[near] == "blue").sum(), (teams[near] == "red").sum()
        if blue >= 2 and red >= 2 and near.sum() >= min_players:
            if best is None or near.sum() > best[2]:
                center = pos[near].mean(axis=0)
                best = (center[0], center[1], int(near.sum()))
    return best


