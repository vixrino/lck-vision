import pandas as pd

from . import minimap, portraits
from .layout import LCK_2025
from .video import iter_frames, read_frame


def track(path, ref_time, every=1.0, start=0.0, end=None, layout=LCK_2025):
    ref = read_frame(path, ref_time)
    layout = layout.scaled(ref.shape[1])
    templates = portraits.templates(ref, layout)
    names = portraits.players()

    rows = []
    for t, frame in iter_frames(path, every, start, end):
        mm = layout.minimap.crop(frame)
        if not minimap.is_ingame(mm):
            continue
        for d in minimap.locate(mm, templates):
            team, role = names[d.player]
            rows.append({"t": round(t, 2), "team": team, "role": role, "x": d.x, "y": d.y, "score": d.score})

    return pd.DataFrame(rows, columns=["t", "team", "role", "x", "y", "score"])


