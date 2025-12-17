import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fights, stats, zones
from .portraits import ROLES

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


def density(df, bins=64, blur=2.0):
    hist, _, _ = np.histogram2d(df["y"], df["x"], bins=bins, range=[[0, 1], [0, 1]])
    hist = cv2.GaussianBlur(hist, (0, 0), blur)
    return hist / hist.max() if hist.max() > 0 else hist


def faded(background):
    gray = cv2.cvtColor(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(gray, 0.8, cv2.cvtColor(background, cv2.COLOR_BGR2RGB), 0.2, 0)


def show_map(ax, background):
    ax.imshow(faded(background), extent=[0, 1, 1, 0])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def overlay(ax, df, team, background):
    show_map(ax, background)
    heat = cv2.resize(density(df), (256, 256), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    rgba = plt.get_cmap(TEAM_CMAPS[team])(0.35 + 0.65 * heat)
    rgba[..., 3] = (heat * 1.6).clip(0, 0.85)
    ax.imshow(rgba, extent=[0, 1, 1, 0])


def player_heatmaps(df, background, path):
    fig, axes = plt.subplots(2, 5, figsize=(14, 6.2))
    for row, team in enumerate(["blue", "red"]):
        for col, role in enumerate(ROLES):
            ax = axes[row, col]
            overlay(ax, df[(df.team == team) & (df.role == role)], team, background)
            ax.set_title(f"{team} {role}", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def team_heatmaps(df, background, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, team in zip(axes, ["blue", "red"]):
        overlay(ax, df[df.team == team], team, background)
        ax.set_title(f"{team} side", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


PHASES = [("0-14 min", 0, 14 * 60), ("14-25 min", 14 * 60, 25 * 60), ("25 min+", 25 * 60, None)]


def phase_heatmaps(df, background, path):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    for row, team in enumerate(["blue", "red"]):
        for col, (name, start, end) in enumerate(PHASES):
            g = df[(df.team == team) & (df.game_time >= start)]
            if end is not None:
                g = g[g.game_time < end]
            overlay(axes[row, col], g, team, background)
            axes[row, col].set_title(f"{team} side, {name}", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def jungle_chart(table, path):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(table.columns))
    for i, team in enumerate(table.index):
        bars = ax.bar(x + (i - 0.5) * 0.38, table.loc[team], 0.36, color=TEAM_COLORS[team], label=f"{team} jungle")
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(x, [f"near {lane}" for lane in table.columns])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("jungler time near each lane (0-14 min)", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def segments(g, max_gap=3, max_jump=0.1):
    jump = (g[["x", "y"]].diff() ** 2).sum(axis=1) ** 0.5
    breaks = ((g["game_time"].diff() > max_gap) | (jump > max_jump)).cumsum()
    return [part for _, part in g.groupby(breaks)]


def jungle_paths(df, background, path, start=90, until=210):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    show_map(ax, background)
    early = df[(df.role == "jungle") & df.game_time.between(start, until)]
    for team, g in early.groupby("team"):
        g = g.sort_values("game_time")
        for i, part in enumerate(segments(g)):
            ax.plot(part.x, part.y, color=TEAM_COLORS[team], lw=2, label=f"{team} jungle" if i == 0 else None)
        ax.scatter(g.x.iloc[0], g.y.iloc[0], color=TEAM_COLORS[team], s=60, edgecolor="white", lw=2, zorder=3)
    ax.set_title(f"jungle pathing ({start // 60}:{start % 60:02d} - {until // 60}:{until % 60:02d})", color=TEXT)
    ax.legend(loc="lower right", frameon=False, labelcolor="white")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def zone_table(df, path):
    order = [(team, role) for team in ["blue", "red"] for role in ROLES]
    table = zones.occupancy(df).reindex(order, fill_value=0) * 100
    table.index = [f"{t} {r}" for t, r in table.index]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.imshow(table.to_numpy(), cmap="Greys", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 50 else TEXT, fontsize=9)
    ax.set_title("% of time spent in each zone", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fight_timeline(found, length, path):
    fig, ax = plt.subplots(figsize=(10, 2.4))
    for i, f in enumerate(found):
        ax.barh(0, f.duration, left=f.start, height=0.5, color="#555555")
        ax.text(f.start + f.duration / 2, 0.4 + 0.45 * (i % 2), zones.zone(f.x, f.y), ha="center", fontsize=8, color=TEXT)
    ticks = np.arange(0, length + 1, 300)
    ax.set_xticks(ticks, [f"{int(t // 60)}:00" for t in ticks])
    ax.set_yticks([])
    ax.set_xlim(0, length)
    ax.set_ylim(-0.5, 1.4)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"{len(found)} fights detected", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(df, out, background):
    out.mkdir(parents=True, exist_ok=True)
    player_heatmaps(df, background, out / "heatmaps_players.png")
    team_heatmaps(df, background, out / "heatmaps_teams.png")
    jungle_paths(df, background, out / "jungle_paths.png")
    phase_heatmaps(df, background, out / "heatmaps_phases.png")
    zone_table(df, out / "zones.png")
    presence = stats.jungle_presence(df)
    jungle_chart(presence, out / "jungle_presence.png")

    players = stats.player_stats(df)
    players.to_csv(out / "players.csv", index=False)

    found = fights.detect(df)
    fight_timeline(found, df.game_time.max(), out / "fights.png")
    pd.DataFrame(fights.describe(found)).to_csv(out / "fights.csv", index=False)

    summary = {
        "length": round(float(df.game_time.max())),
        "players": players.to_dict("records"),
        "jungle_presence": presence.to_dict("index"),
        "fights": fights.describe(found),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"report -> {out} ({len(found)} fights)")
