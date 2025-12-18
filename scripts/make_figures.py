import sys
from pathlib import Path

import cv2
import numpy as np

from lckvision import draw, icons, portraits, tracker
from lckvision.cli import BACKGROUND, ICONS, load_background
from lckvision.video import read_frame

if len(sys.argv) < 5:
    raise SystemExit("usage: make_figures.py VIDEO REF_TIME OUT_DIR T [T ...]")

video, ref_time, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
times = [float(t) for t in sys.argv[4:]]

layout = tracker.video_layout(video)
ref = read_frame(video, ref_time)
background = load_background(BACKGROUND)
learned = icons.load(ICONS)
templates = icons.templates(learned)
Path(out).mkdir(parents=True, exist_ok=True)

cv2.imwrite(f"{out}/layout.jpg", draw.layout_overlay(ref, layout), [cv2.IMWRITE_JPEG_QUALITY, 85])

strip = cv2.hconcat(portraits.extract(ref, layout))
cv2.imwrite(f"{out}/portraits.png", cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))

side = 68
pairs = [np.vstack([cv2.resize(p, (side, side)), cv2.resize(i, (side, side), interpolation=cv2.INTER_NEAREST)])
         for p, i in zip(portraits.extract(ref, layout), learned)]
cv2.imwrite(f"{out}/icons.png", cv2.hconcat([cv2.copyMakeBorder(p, 0, 0, 2, 2, cv2.BORDER_CONSTANT) for p in pairs]))

raw = layout.minimap.crop(read_frame(video, times[0]))
pair = np.hstack([raw, background])
cv2.imwrite(f"{out}/clean_minimap.jpg", cv2.resize(pair, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 88])

panels = []
for t in times:
    mm = layout.minimap.crop(read_frame(video, t))
    panels.append(draw.annotate(mm, tracker.detect_frame(mm, templates, background), scale=3))
cv2.imwrite(f"{out}/detection.jpg", cv2.hconcat(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
