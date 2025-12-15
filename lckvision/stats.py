import numpy as np
import pandas as pd

from .portraits import PLAYERS
from .zones import zone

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


def nearest_teammate(df):
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(["game_time", "team"]):
        if len(g) < 2:
            continue
        pos = g[["x", "y"]].to_numpy()
        dist = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1))
        np.fill_diagonal(dist, np.inf)
        out[g.index] = dist.min(axis=1)
    return out


def player_stats(df):
    df = df.assign(
        enemy_half=~own_half(df["team"].to_numpy(), df["x"].to_numpy(), df["y"].to_numpy()),
        teammate=nearest_teammate(df),
    )
    frames = df["game_time"].nunique()
    rows = []
    for team, role in PLAYERS:
        g = df[(df.team == team) & (df.role == role)]
        rows.append({
            "team": team,
            "role": role,
            "seen": round(100 * len(g) / frames) if frames else 0,
            "distance": round(100 * distance_per_minute(g), 1) if len(g) else 0.0,
            "enemy_half": round(100 * g["enemy_half"].mean()) if len(g) else 0,
            "teammate": round(100 * g["teammate"].mean(), 1) if g["teammate"].notna().any() else None,
        })
    return pd.DataFrame(rows)


def nearest_lane(x, y, max_dist=0.12):
    if zone(x, y) in ("blue base", "red base"):
        return None
    dist = {"top": min(x, y), "mid": abs(x + y - 1) / 2 ** 0.5, "bot": min(1 - x, 1 - y)}
    lane = min(dist, key=dist.get)
    return lane if dist[lane] < max_dist else None


def jungle_presence(df, until=EARLY):
    early = df[(df.role == "jungle") & df.game_time.between(0, until)]
    table = pd.DataFrame(0.0, index=["blue", "red"], columns=LANES)
    for team, g in early.groupby("team"):
        lanes = pd.Series([nearest_lane(x, y) for x, y in zip(g.x, g.y)], dtype=object)
        table.loc[team] = (lanes.value_counts() / len(g) * 100).reindex(LANES, fill_value=0)
    return table.round(1)
