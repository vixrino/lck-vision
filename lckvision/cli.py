import argparse
from pathlib import Path

import cv2
import pandas as pd

from . import background, draw, minimap, portraits, report, tracker
from .layout import LCK_2025
from .video import read_frame


def cmd_track(args):
    df = tracker.track(args.video, args.ref, args.every, args.start, args.end)
    df = tracker.smooth(df)
    df = tracker.add_game_time(df, args.game_start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} detections -> {args.out}")


def cmd_frame(args):
    ref = read_frame(args.video, args.ref)
    frame = read_frame(args.video, args.t)
    layout = LCK_2025.scaled(frame.shape[1])
    names = portraits.players()
    mm = layout.minimap.crop(frame)
    bg = cv2.imread(args.background) if args.background else None
    rows = []
    for d in minimap.locate(mm, portraits.templates(ref, layout), bg):
        team, role = names[d.player]
        rows.append({"team": team, "role": role, "x": d.x, "y": d.y})
    cv2.imwrite(args.out, draw.annotate(mm, rows))
    print(f"{len(rows)} champions -> {args.out}")


def cmd_background(args):
    frame = read_frame(args.video, 0)
    layout = LCK_2025.scaled(frame.shape[1])
    img = background.clean_minimap(args.video, args.every, layout)
    cv2.imwrite(args.out, img)
    print(f"clean minimap -> {args.out}")


def cmd_report(args):
    df = pd.read_csv(args.csv)
    report.build(df, Path(args.out), cv2.imread(args.background))


def main():
    parser = argparse.ArgumentParser(prog="lckvision")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("track")
    p.add_argument("video")
    p.add_argument("--ref", type=float, required=True, help="timestamp (s) where all 10 portraits are visible")
    p.add_argument("--every", type=float, default=1.0)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float)
    p.add_argument("--game-start", type=float, help="timestamp (s) where the in-game clock shows 0:00")
    p.add_argument("-o", "--out", default="output/tracks.csv")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("frame")
    p.add_argument("video")
    p.add_argument("t", type=float)
    p.add_argument("--ref", type=float, required=True)
    p.add_argument("--background", help="clean minimap from the background command")
    p.add_argument("-o", "--out", default="output/frame.png")
    p.set_defaults(func=cmd_frame)

    p = sub.add_parser("background")
    p.add_argument("video")
    p.add_argument("--every", type=float, default=15)
    p.add_argument("-o", "--out", default="output/minimap.png")
    p.set_defaults(func=cmd_background)

    p = sub.add_parser("report")
    p.add_argument("csv")
    p.add_argument("--background", default="output/minimap.png")
    p.add_argument("-o", "--out", default="output/report")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)
