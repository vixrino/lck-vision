import argparse
from pathlib import Path

import cv2
import pandas as pd

from . import background, draw, icons, report, tracker
from .video import read_frame

REF_HELP = "timestamp (s) where all 10 portraits are visible"
BACKGROUND = "output/minimap.png"
ICONS = "output/icons.png"


def load_background(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"{path} not found, run `lckvision background` first")
    return img


def save_image(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def cmd_icons(args):
    templates, layout = tracker.load_templates(args.video, args.ref)
    learned = icons.learn(args.video, templates, layout, load_background(args.background), args.every)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    icons.save(learned, args.out)
    print(f"{len(learned)} icons -> {args.out}")


def cmd_track(args):
    templates = icons.templates(icons.load(args.icons))
    df = tracker.track(args.video, templates, load_background(args.background), args.every, args.start, args.end)
    df = tracker.add_game_time(df, args.game_start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} detections -> {args.out}")


def cmd_frame(args):
    templates = icons.templates(icons.load(args.icons))
    layout = tracker.video_layout(args.video)
    mm = layout.minimap.crop(read_frame(args.video, args.t))
    rows = tracker.detect_frame(mm, templates, load_background(args.background))
    save_image(args.out, draw.annotate(mm, rows))
    print(f"{len(rows)} champions -> {args.out}")


def cmd_background(args):
    layout = tracker.video_layout(args.video)
    save_image(args.out, background.clean_minimap(args.video, args.every, layout))
    print(f"clean minimap -> {args.out}")


def cmd_report(args):
    df = pd.read_csv(args.csv)
    if df.empty:
        raise SystemExit("no detections in csv")
    df = tracker.fill_gaps(tracker.smooth(df))
    report.build(df, Path(args.out), load_background(args.background))


def main():
    parser = argparse.ArgumentParser(prog="lckvision")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("background", help="clean minimap (median over the game)")
    p.add_argument("video")
    p.add_argument("--every", type=float, default=15, help="seconds between sampled frames")
    p.add_argument("-o", "--out", default=BACKGROUND)
    p.set_defaults(func=cmd_background)

    p = sub.add_parser("icons", help="learn the 10 minimap icons from the hud portraits")
    p.add_argument("video")
    p.add_argument("--ref", type=float, required=True, help=REF_HELP)
    p.add_argument("--every", type=float, default=10, help="seconds between sampled frames")
    p.add_argument("--background", default=BACKGROUND)
    p.add_argument("-o", "--out", default=ICONS)
    p.set_defaults(func=cmd_icons)

    p = sub.add_parser("track", help="positions of the 10 players -> csv")
    p.add_argument("video")
    p.add_argument("--icons", default=ICONS)
    p.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames")
    p.add_argument("--start", type=float, default=0.0, help="start of the video (s)")
    p.add_argument("--end", type=float, help="end of the video (s)")
    p.add_argument("--game-start", type=float, help="timestamp (s) where the in-game clock shows 0:00")
    p.add_argument("--background", default=BACKGROUND)
    p.add_argument("-o", "--out", default="output/raw.csv")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("frame", help="draw the detections on one frame")
    p.add_argument("video")
    p.add_argument("t", type=float, help="timestamp (s) to annotate")
    p.add_argument("--icons", default=ICONS)
    p.add_argument("--background", default=BACKGROUND)
    p.add_argument("-o", "--out", default="output/frame.png")
    p.set_defaults(func=cmd_frame)

    p = sub.add_parser("report", help="heatmaps, jungle pathing, zones and fights")
    p.add_argument("csv")
    p.add_argument("--background", default=BACKGROUND)
    p.add_argument("-o", "--out", default="output/report")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)
