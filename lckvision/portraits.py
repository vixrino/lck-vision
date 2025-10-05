import cv2

from .minimap import icon_templates

ROLES = ["top", "jungle", "mid", "adc", "support"]


def players():
    return [("blue", role) for role in ROLES] + [("red", role) for role in ROLES]


def extract(frame, layout):
    rects = layout.blue_portraits + layout.red_portraits
    return [r.crop(frame).copy() for r in rects]


def templates(frame, layout):
    return [icon_templates(p) for p in extract(frame, layout)]


def save_strip(portraits, path):
    cv2.imwrite(str(path), cv2.hconcat(portraits))
