import pandas as pd

from . import minimap, portraits
from .background import clean_minimap
from .layout import LCK_2025
from .video import iter_frames, read_frame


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


def smooth(df, max_jump=0.25):
    out = []
    for _, g in df.sort_values("t").groupby(["team", "role"]):
        jump = (g[["x", "y"]].diff() ** 2).sum(axis=1) ** 0.5
        dt = g["t"].diff().fillna(1)
        out.append(g[(jump / dt <= max_jump) | jump.isna() | (dt > 10)])
    return pd.concat(out).sort_values(["t", "team", "role"]).reset_index(drop=True)


def add_game_time(df, game_start=None):
    df = df.copy()
    start = df["t"].min() if game_start is None else game_start
    df.insert(1, "game_time", df["t"] - start)
    return df
