import cv2
import numpy as np


def fake_portrait(seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 6, 3), dtype=np.uint8)
    return cv2.resize(small, (34, 34), interpolation=cv2.INTER_NEAREST)


def paste_icon(minimap, portrait, cx, cy, size=13):
    icon = cv2.resize(portrait[3:-3, 3:-3], (size, size), interpolation=cv2.INTER_AREA)
    x, y = cx - size // 2, cy - size // 2
    minimap[y:y + size, x:x + size] = icon


