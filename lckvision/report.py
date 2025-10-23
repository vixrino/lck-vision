import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


