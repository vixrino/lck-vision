import sys

import cv2
import pandas as pd
from PIL import Image

from lckvision import draw
from lckvision.layout import LCK_2025
from lckvision.video import iter_frames

if len(sys.argv) != 6:
    raise SystemExit("usage: make_gif.py VIDEO CSV START END OUT")

video, csv, start, end, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
tracks = pd.read_csv(csv)

images = []
for t, frame in iter_frames(video, 1.0, start, end):
    layout = LCK_2025.scaled(frame.shape[1], frame.shape[0])
    mm = layout.minimap.crop(frame)
    img = draw.annotate(mm, tracks[tracks.t.round() == round(t)].to_dict("records"), scale=2)
    images.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).quantize(24, dither=Image.Dither.NONE))

images[0].save(out, save_all=True, append_images=images[1:], duration=250, loop=0)
print(f"{len(images)} frames -> {out}")
