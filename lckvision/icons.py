import cv2
import numpy as np


RADIUS = 7
SIZE = 2 * RADIUS + 1
LEARN_SCORE = 0.8


def patch(mm, x, y):
    padded = cv2.copyMakeBorder(mm, RADIUS, RADIUS, RADIUS, RADIUS, cv2.BORDER_REPLICATE)
    return padded[y:y + SIZE, x:x + SIZE]


def median_icon(patches):
    return np.median(np.stack(patches), axis=0).astype(np.uint8)


