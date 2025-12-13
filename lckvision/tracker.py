import numpy as np
import pandas as pd

from . import minimap, portraits
from .layout import LCK_2025
from .portraits import PLAYERS
from .video import iter_frames, read_frame


def load_templates(path, ref_time, layout=LCK_2025):
    ref = read_frame(path, ref_time)
    layout = layout.scaled(ref.shape[1], ref.shape[0])
    return portraits.templates(ref, layout), layout


def to_rows(detections):
    return [
        {"team": PLAYERS[d.player][0], "role": PLAYERS[d.player][1], "x": d.x, "y": d.y, "score": d.score}
        for d in detections
    ]


def detect_frame(mm, templates, background=None):
    return to_rows(minimap.locate(mm, templates, background))


def video_layout(path, layout=LCK_2025):
    frame = read_frame(path, 0)
    return layout.scaled(frame.shape[1], frame.shape[0])


def track(path, templates, background, every=1.0, start=0.0, end=None, max_gap=2):
    layout = video_layout(path)
    rows, previous, last_t = [], [], None
    for t, frame in iter_frames(path, every, start, end):
        mm = layout.minimap.crop(frame)
        if not minimap.is_ingame(mm):
            continue
        if last_t is None or t - last_t > max_gap:
            previous = []
        previous = minimap.locate(mm, templates, background, previous)
        last_t = t
        rows += [{"t": round(t, 2), **r} for r in to_rows(previous)]
    return pd.DataFrame(rows, columns=["t", "team", "role", "x", "y", "score"])


def smooth(df, window=5, max_dist=0.12):
    if df.empty:
        return df
    out = []
    for _, g in df.sort_values("t").groupby(["team", "role"]):
        median = g[["x", "y"]].rolling(window, center=True, min_periods=1).median()
        dist = ((g[["x", "y"]] - median) ** 2).sum(axis=1) ** 0.5
        out.append(g[dist <= max_dist])
    return pd.concat(out).sort_values(["t", "team", "role"]).reset_index(drop=True)


def fill_gaps(df, max_gap=3):
    if df.empty:
        return df
    grid = np.sort(df["t"].unique())
    offset = (df["t"] - df["game_time"]).iloc[0]
    out = []
    for (team, role), g in df.groupby(["team", "role"]):
        g = g.drop_duplicates("t").set_index("t").reindex(grid)
        seen = pd.Series(np.where(g["x"].notna(), g.index, np.nan), index=g.index)
        gap = seen.bfill() - seen.ffill()
        g[["x", "y"]] = g[["x", "y"]].interpolate(method="index", limit_area="inside")
        g = g[g["x"].notna() & (gap <= max_gap)].assign(team=team, role=role)
        out.append(g.reset_index().assign(game_time=lambda d: d["t"] - offset))
    return pd.concat(out)[df.columns].sort_values(["t", "team", "role"]).reset_index(drop=True)


def add_game_time(df, game_start=None):
    df = df.copy()
    start = df["t"].min() if game_start is None else game_start
    df.insert(1, "game_time", df["t"] - start)
    return df
