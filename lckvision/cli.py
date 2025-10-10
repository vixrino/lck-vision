from pathlib import Path

from . import tracker


def cmd_track(args):
    df = tracker.track(args.video, args.ref, args.every, args.start, args.end)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} detections -> {args.out}")


