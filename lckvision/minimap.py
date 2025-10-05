from dataclasses import dataclass

import cv2

ICON_SIZES = range(11, 16)
MIN_SCORE = 0.7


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


def is_ingame(minimap):
    return lane_ratio(minimap) > 0.03


