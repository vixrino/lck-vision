import sys

import cv2
import numpy as np

from lckvision import draw, minimap, portraits
from lckvision.layout import LCK_2025
from lckvision.video import read_frame

video, ref_time, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
times = [float(t) for t in sys.argv[4:]]

ref = read_frame(video, ref_time)
layout = LCK_2025.scaled(ref.shape[1])
background = cv2.imread("output/minimap.png")
templates = portraits.templates(ref, layout)
names = portraits.players()

cv2.imwrite(f"{out}/layout.jpg", draw.layout_overlay(ref, layout), [cv2.IMWRITE_JPEG_QUALITY, 85])

strip = cv2.hconcat(portraits.extract(ref, layout))
cv2.imwrite(f"{out}/portraits.png", cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))

raw = layout.minimap.crop(read_frame(video, times[0]))
pair = np.hstack([raw, background])
cv2.imwrite(f"{out}/clean_minimap.jpg", cv2.resize(pair, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 88])

panels = []
for t in times:
    mm = layout.minimap.crop(read_frame(video, t))
    rows = [
        {"team": names[d.player][0], "role": names[d.player][1], "x": d.x, "y": d.y}
        for d in minimap.locate(mm, templates, background)
    ]
    panels.append(draw.annotate(mm, rows, scale=3))
cv2.imwrite(f"{out}/detection.jpg", cv2.hconcat(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
