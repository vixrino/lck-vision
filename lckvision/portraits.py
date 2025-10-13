import cv2

ROLES = ["top", "jungle", "mid", "adc", "support"]


def players():
    return [("blue", role) for role in ROLES] + [("red", role) for role in ROLES]


def extract(frame, layout):
    rects = layout.blue_portraits + layout.red_portraits
    return [r.crop(frame).copy() for r in rects]


def save_strip(portraits, path):
    cv2.imwrite(str(path), cv2.hconcat(portraits))
