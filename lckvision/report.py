import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TEAM_COLORS = {"blue": "#2a6fdb", "red": "#d6453d"}
TEAM_CMAPS = {"blue": "Blues", "red": "Reds"}
TEXT = "#333333"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def density(df, bins=48, blur=2.5):
    hist, _, _ = np.histogram2d(df["y"], df["x"], bins=bins, range=[[0, 1], [0, 1]])
    hist = cv2.GaussianBlur(hist, (0, 0), blur)
    return hist / hist.max() if hist.max() > 0 else hist


