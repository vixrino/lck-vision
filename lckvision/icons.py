import cv2
import numpy as np

from . import minimap
from .video import iter_frames

RADIUS = 7
SIZE = 2 * RADIUS + 1
LEARN_SCORE = 0.8


def patch(mm, x, y):
    padded = cv2.copyMakeBorder(mm, RADIUS, RADIUS, RADIUS, RADIUS, cv2.BORDER_REPLICATE)
    return padded[y:y + SIZE, x:x + SIZE]


def median_icon(patches):
    return np.median(np.stack(patches), axis=0).astype(np.uint8)


def learn(path, templates, layout, background, every=10, n=40):
    found = [[] for _ in templates]
    for _, frame in iter_frames(path, every):
        mm = minimap.remove_camera(layout.minimap.crop(frame))
        if not minimap.is_ingame(mm):
            continue
        h, w = mm.shape[:2]
        for d in minimap.locate(mm, templates, background, min_score=LEARN_SCORE):
            found[d.player].append((d.score, patch(mm, round(d.x * w), round(d.y * h))))

    icons = []
    for player, hits in enumerate(found):
        if not hits:
            raise ValueError(f"player {player} was never detected, check --ref")
        best = sorted(hits, key=lambda hit: -hit[0])[:n]
        icons.append(median_icon([p for _, p in best]))
    return icons


def templates(icons):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (RADIUS, RADIUS), RADIUS, 255, -1)
    mask = cv2.merge([mask] * 3)
    return [[(icon, mask)] for icon in icons]


def save(icons, path):
    cv2.imwrite(str(path), cv2.hconcat(icons))


def load(path):
    strip = cv2.imread(str(path))
    if strip is None:
        raise SystemExit(f"{path} not found, run `lckvision icons` first")
    return [strip[:, i * SIZE:(i + 1) * SIZE] for i in range(strip.shape[1] // SIZE)]
