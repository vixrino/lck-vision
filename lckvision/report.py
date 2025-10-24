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


def show_map(ax, background):
    ax.imshow(cv2.cvtColor(background, cv2.COLOR_BGR2RGB), extent=[0, 1, 1, 0])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def overlay(ax, df, team, background):
    show_map(ax, background)
    heat = np.ma.masked_less(density(df), 0.08)
    ax.imshow(heat, extent=[0, 1, 1, 0], cmap=TEAM_CMAPS[team], alpha=0.75, vmin=0, vmax=1)


