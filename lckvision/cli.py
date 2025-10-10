from pathlib import Path

import cv2

from . import draw, minimap, portraits, tracker
from .layout import LCK_2025
from .video import read_frame


def cmd_track(args):
    df = tracker.track(args.video, args.ref, args.every, args.start, args.end)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} detections -> {args.out}")


def cmd_frame(args):
    ref = read_frame(args.video, args.ref)
    frame = read_frame(args.video, args.t)
    layout = LCK_2025
    names = portraits.players()
    mm = layout.minimap.crop(frame)
    rows = []
    for d in minimap.locate(mm, portraits.templates(ref, layout)):
        team, role = names[d.player]
        rows.append({"team": team, "role": role, "x": d.x, "y": d.y})
    cv2.imwrite(args.out, draw.annotate(mm, rows))
    print(f"{len(rows)} champions -> {args.out}")


