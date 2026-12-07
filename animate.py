"""Animated GIF of one walls episode: the fixed 5 m standoff (B1) and the active planner side by side.

Both run the same seed, so they face the same gesture, person walk, wind and walls. Top: top-down
view with walls, person and palm direction, drone, camera field of view and line of sight (green =
palm seen, red = not seen). Bottom: the gesture belief b(g). A method's panel freezes once it decides.
The seed is an illustrative case where the walls hurt the fixed standoff; the Monte Carlo study
(experiments.py) gives the typical behaviour.

Run from the project root:  python -m animate            (~1 min)
Writes results/episode_walls.gif and results/fig_episode_snapshot.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle, Wedge

from drone_sensor import W_px, alpha
from dynamics import DT, WIND_LEVELS
from sim import COMMIT, run_episode
from target import SensorModel, hand_position

SEED = 31
WIND = "moderate"
METHODS = {"fixed 5 m (B1)": ("fixed", {"r_fix": 5.0}), "active (ours)": ("active", {})}
HALF_FOV = np.arctan(W_px / 2 / alpha)      # horizontal half field of view [rad]
FOV_RANGE = 6.0                             # length of the drawn field-of-view wedge [m]
FPS = 10                                    # 1 frame per sim step = real time
HOLD = 15                                   # extra frames at the end
VIEW = 9.0                                  # half-width of the top-down view [m]
RESULTS = Path("results")


def draw_scene(ax, log, k, title, classes, gesture):
    """Top-down view at step k (clamped to the end of this method's episode)."""
    k = min(k, len(log["t"]) - 1)
    x, p, heading, seen = log["x"][k], log["p"][k], float(log["heading"][k]), bool(log["visible"][k])
    hand = hand_position(p)
    yaw = np.arctan2(hand[1] - x[1], hand[0] - x[0])
    c = p                                                     # keep the person centred
    ax.clear()
    for x0, x1, y0, y1, _ in log["walls"]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.35"))
    ax.add_patch(Wedge(x[:2], FOV_RANGE, np.degrees(yaw - HALF_FOV), np.degrees(yaw + HALF_FOV),
                       color="tab:blue", alpha=0.12))
    ax.plot(log["x"][:k + 1, 0], log["x"][:k + 1, 1], color="tab:blue", lw=1, alpha=0.6)
    ax.plot(log["p"][:k + 1, 0], log["p"][:k + 1, 1], color="tab:orange", lw=1, alpha=0.6)
    ax.plot([x[0], hand[0]], [x[1], hand[1]], color="tab:green" if seen else "tab:red", lw=1.5, ls="--")
    ax.plot(*p, "o", color="tab:orange", ms=9)
    ax.annotate("", p + 1.2 * np.array([np.cos(heading), np.sin(heading)]), p,
                arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2))
    ax.plot(*x[:2], "^", color="tab:blue", ms=10)
    ax.text(x[0] + 0.3, x[1] + 0.3, f"{x[2]:.1f} m", fontsize=7, color="tab:blue")
    ax.set_xlim(c[0] - VIEW, c[0] + VIEW)
    ax.set_ylim(c[1] - VIEW, c[1] + VIEW)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    done = k == len(log["t"]) - 1
    status = f"decided '{classes[int(np.argmax(log['b'][k]))]}' at {log['t'][k] + DT:.1f} s" if done \
        else f"t = {log['t'][k]:.1f} s   {'palm seen' if seen else 'palm hidden'}"
    ax.set_title(f"{title}\n{status}", fontsize=9)


def draw_belief(ax, log, k, classes, gesture):
    k = min(k, len(log["t"]) - 1)
    ax.clear()
    colors = ["tab:green" if i == gesture else "0.6" for i in range(len(classes))]
    ax.bar(range(len(classes)), log["b"][k], color=colors)
    ax.axhline(COMMIT, color="k", ls=":", lw=1)
    ax.set_xticks(range(len(classes)), classes, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("b(g)", fontsize=8)


def main():
    sensor = SensorModel()
    classes = [str(c) for c in sensor.classes]
    runs = {label: run_episode(pol, WIND_LEVELS[WIND], SEED, sensor, record=True, walls=True, **kw)
            for label, (pol, kw) in METHODS.items()}
    gesture = next(iter(runs.values()))["gesture"]
    n_frames = max(len(r["log"]["t"]) for r in runs.values()) + HOLD

    fig, axes = plt.subplots(2, len(runs), figsize=(9, 6.2), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{WIND} wind, 2 m walls, true gesture = '{classes[gesture]}'  (green bar); "
                 f"decide at b ≥ {COMMIT}", fontsize=10)

    def frame(k):
        for col, (label, res) in enumerate(runs.items()):
            draw_scene(axes[0, col], res["log"], k, label, classes, gesture)
            draw_belief(axes[1, col], res["log"], k, classes, gesture)
        return []

    fig.tight_layout(rect=(0, 0, 1, 0.95))                    # leave room for the suptitle
    RESULTS.mkdir(exist_ok=True)
    FuncAnimation(fig, frame, frames=n_frames).save(RESULTS / "episode_walls.gif", writer=PillowWriter(fps=FPS),
                                                   dpi=80)
    frame(int(round(3.0 / DT)))                                # still frame for the report, t = 3 s
    fig.savefig(RESULTS / "fig_episode_snapshot.png", dpi=200)
    for label, res in runs.items():
        print(f"{label:16s} decided {classes[res['decision']]!r} at {res['t_decide']:.1f} s "
              f"(true {classes[gesture]!r})")


if __name__ == "__main__":
    main()
