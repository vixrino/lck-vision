from dataclasses import dataclass

import numpy as np

from .zones import zone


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


def detect(df, max_gap=6, min_duration=4):
    hits = []
    for t, snapshot in df.groupby("game_time"):
        hit = fight_at(snapshot)
        if hit:
            hits.append((t, *hit))

    fights = []
    for t, x, y, size in hits:
        last = fights[-1] if fights else None
        if last and t - last.end <= max_gap:
            last.end = t
            if size > last.size:
                last.x, last.y, last.size = x, y, size
        else:
            fights.append(Fight(t, t, x, y, size))

    return [f for f in fights if f.duration >= min_duration]


def clock(seconds):
    sign = "-" if seconds < 0 else ""
    minutes, seconds = divmod(int(abs(seconds)), 60)
    return f"{sign}{minutes:02d}:{seconds:02d}"


def describe(fights):
    return [
        {
            "start": f"{int(f.start // 60):02d}:{int(f.start % 60):02d}",
            "duration": int(f.duration),
            "players": f.size,
            "zone": zone(f.x, f.y),
        }
        for f in fights
    ]
