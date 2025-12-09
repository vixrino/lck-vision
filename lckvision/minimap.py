from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

PAD = 8
ICON_SIZES = range(11, 14)
MIN_SCORE = 0.72
KEEP_SCORE = 0.62
PRIOR_RADIUS = 12
POOL = ThreadPoolExecutor()


@dataclass
class Detection:
    player: int
    x: float
    y: float
    score: float


def lane_ratio(minimap):
    hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lanes = (h > 15) & (h < 40) & (s > 30) & (s < 140) & (v > 110)
    return lanes.mean()


def wall_ratio(minimap):
    return (cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)[..., 2] < 45).mean()


def is_ingame(minimap):
    return 0.04 < lane_ratio(minimap) < 0.14 and 0.28 < wall_ratio(minimap) < 0.42


def remove_camera(minimap):
    white = (minimap.min(axis=2) > 170).astype(np.uint8)
    lines = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))
    lines |= cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((15, 1), np.uint8))
    if not lines.any():
        return minimap
    return cv2.inpaint(minimap, cv2.dilate(lines, np.ones((3, 3), np.uint8)), 2, cv2.INPAINT_TELEA)


def icon_templates(portrait):
    inner = portrait[3:-3, 3:-3]
    templates = []
    for size in ICON_SIZES:
        icon = cv2.resize(inner, (size, size), interpolation=cv2.INTER_AREA)
        mask = np.zeros((size, size), np.uint8)
        cv2.circle(mask, (size // 2, size // 2), size // 2, 255, -1)
        templates.append((icon, cv2.merge([mask] * 3)))
    return templates


def score_map(minimap, templates):
    padded = cv2.copyMakeBorder(minimap, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    h, w = minimap.shape[:2]
    best = np.full((h, w), -1.0, np.float32)

    for icon, mask in templates:
        size = icon.shape[0]
        res = cv2.matchTemplate(padded, icon, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1)
        off = PAD - size // 2
        best = np.maximum(best, res[off:off + h, off:off + w])

    return best


def foreground(minimap, background, threshold=35):
    moved = cv2.absdiff(minimap, background).max(axis=2) > threshold
    return cv2.blur(moved.astype(np.float32), (9, 9))


def nearby(shape, point, radius=PRIOR_RADIUS, bonus=0.1):
    near = np.zeros(shape, np.float32)
    cv2.circle(near, point, radius, bonus, -1)
    return near


def locate(minimap, templates_by_player, background=None, previous=(), min_score=MIN_SCORE, keep_score=KEEP_SCORE, radius=4):
    minimap = remove_camera(minimap)
    h, w = minimap.shape[:2]
    fg = None if background is None else foreground(minimap, background)
    maps = POOL.map(lambda templates: score_map(minimap, templates), templates_by_player)
    last_seen = {d.player: (round(d.x * w), round(d.y * h)) for d in previous}
    candidates = []
    for player, scores in enumerate(maps):
        if fg is not None:
            scores[fg < 0.45] = -1
        ranked = scores + nearby(scores.shape, last_seen[player]) if player in last_seen else scores
        candidates.append((ranked.max(), player, ranked, scores))

    taken = np.zeros((h, w), np.uint8)
    found = []
    for _, player, ranked, scores in sorted(candidates, key=lambda c: -c[0]):
        ranked = np.where(taken > 0, -1, ranked).astype(np.float32)
        _, _, _, (x, y) = cv2.minMaxLoc(ranked)
        last = last_seen.get(player)
        followed = last is not None and np.hypot(x - last[0], y - last[1]) <= PRIOR_RADIUS
        if scores[y, x] < (keep_score if followed else min_score):
            continue
        cv2.circle(taken, (x, y), radius, 1, -1)
        found.append(Detection(player, x / w, y / h, float(scores[y, x])))

    return sorted(found, key=lambda d: d.player)
