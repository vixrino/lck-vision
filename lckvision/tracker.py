import pandas as pd

from . import minimap, portraits
from .layout import LCK_2025
from .portraits import PLAYERS
from .video import iter_frames, read_frame
from .background import clean_minimap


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


def track(path, ref_time, every=1.0, start=0.0, end=None, layout=LCK_2025):
    ref = read_frame(path, ref_time)
    layout = layout.scaled(ref.shape[1])
    templates = portraits.templates(ref, layout)
    background = clean_minimap(path, layout=layout)
    names = portraits.players()

    rows = []
    for t, frame in iter_frames(path, every, start, end):
        mm = layout.minimap.crop(frame)
        if not minimap.is_ingame(mm):
            continue
        for d in minimap.locate(mm, templates, background):
            team, role = names[d.player]
            rows.append({"t": round(t, 2), "team": team, "role": role, "x": d.x, "y": d.y, "score": d.score})

    return pd.DataFrame(rows, columns=["t", "team", "role", "x", "y", "score"])


def smooth(df, window=5, max_dist=0.12):
    out = []
    for _, g in df.sort_values("t").groupby(["team", "role"]):
        median = g[["x", "y"]].rolling(window, center=True, min_periods=1).median()
        dist = ((g[["x", "y"]] - median) ** 2).sum(axis=1) ** 0.5
        out.append(g[dist <= max_dist])
    return pd.concat(out).sort_values(["t", "team", "role"]).reset_index(drop=True)


def add_game_time(df, game_start=None):
    df = df.copy()
    start = df["t"].min() if game_start is None else game_start
    df.insert(1, "game_time", df["t"] - start)
    return df
