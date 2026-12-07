"""Monte Carlo comparison of the active planner against the baselines, in three wind levels and two
scenes (open field, and random 2 m walls that block the line of sight).

Every method runs the same seeds 0..N_RUNS-1, so in a given (scene, wind, seed) all methods face the
same gesture, person walk, wind and walls (paired comparison). Planner parameters were tuned on
seeds >= 1000, which are disjoint from these.

Run from the project root:  python -m experiments          (~5 min on 8 cores)
Writes results/mc_results.csv, results/fig_mc_decision_time.png, results/fig_entropy_vs_time.png
"""
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamics import DT, WIND_LEVELS
from sim import run_episode
from target import SensorModel, entropy

N_RUNS = 100
METHODS = {                                  # label: (policy, keyword arguments)
    "fixed 3 m (B1)": ("fixed", {"r_fix": 3.0}),
    "fixed 5 m (B1)": ("fixed", {"r_fix": 5.0}),
    "fixed 8 m (B1)": ("fixed", {"r_fix": 8.0}),
    "active, no wind comp. (B2)": ("active_nocomp", {}),
    "active (ours)": ("active", {}),
}
SCENES = {"open field": False, "walls": True}
RESULTS = Path("results")
T_CURVE = np.arange(0, 15.0 + 1e-9, DT)     # time axis for the entropy curves [s]

_sensor = None


def entropy_curve(log):
    """Belief entropy at each time in T_CURVE; after the decision it stays at its final value."""
    h = np.array([entropy(b) for b in log["b"]])
    idx = np.minimum((T_CURVE / DT).astype(int), len(h) - 1)
    return h[idx]


def one_run(job):
    """Worker: one episode, reduced to the numbers the study needs (keeps inter-process traffic small)."""
    global _sensor
    _sensor = _sensor or SensorModel()
    scene, level, label, seed = job
    policy, kwargs = METHODS[label]
    r = run_episode(policy, WIND_LEVELS[level], seed, _sensor, record=True, walls=SCENES[scene], **kwargs)
    return (r["t_decide"], r["correct"], r["frac_visible"], r["track_err"], entropy_curve(r["log"]))


def se(a):
    return a.std(ddof=1) / np.sqrt(len(a))


def main():
    RESULTS.mkdir(exist_ok=True)
    groups = [(scene, level, label) for scene in SCENES for level in WIND_LEVELS for label in METHODS]
    jobs = [g + (seed,) for g in groups for seed in range(N_RUNS)]
    with Pool(os.cpu_count()) as pool:
        out = pool.map(one_run, jobs, chunksize=4)

    rows, curves = [], {}
    for n, (scene, level, label) in enumerate(groups):
        res = out[n * N_RUNS:(n + 1) * N_RUNS]
        t, correct, vis, err = (np.array([r[i] for r in res], dtype=float) for i in range(4))
        rows.append({"scene": scene, "wind": level, "method": label,
                     "t_mean": t.mean(), "t_se": se(t), "t_median": np.median(t),
                     "p_correct": correct.mean(), "p_correct_se": se(correct),
                     "frac_visible": vis.mean(), "track_err": err.mean()})
        curves[(scene, level, label)] = np.mean([r[4] for r in res], axis=0)
        print(f"{scene:10s} {level:9s} {label:28s} t = {t.mean():5.2f} ± {se(t):.2f} s   "
              f"correct = {correct.mean():.2f}   in view = {vis.mean():.2f}", flush=True)

    with open(RESULTS / "mc_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    levels, labels = list(WIND_LEVELS), list(METHODS)

    # decision time: one panel per scene, grouped bars, mean ± standard error
    width = 0.8 / len(labels)
    fig, axes = plt.subplots(1, len(SCENES), figsize=(12, 4), sharey=True)
    for ax, scene in zip(axes, SCENES):
        for m, label in enumerate(labels):
            sel = [r for r in rows if r["scene"] == scene and r["method"] == label]
            ax.bar(np.arange(len(levels)) + (m - (len(labels) - 1) / 2) * width,
                   [r["t_mean"] for r in sel], width, yerr=[r["t_se"] for r in sel], capsize=3, label=label)
        ax.set_xticks(range(len(levels)), [f"{lv} wind" for lv in levels])
        ax.set_title(scene)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("time to decision [s]  (mean ± SE)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Time until the gesture belief reaches 0.99, N = {N_RUNS} runs per bar")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_mc_decision_time.png", dpi=200)

    # entropy vs time: rows = scenes, columns = wind levels
    fig, axes = plt.subplots(len(SCENES), len(levels), figsize=(12, 6.5), sharex=True, sharey=True)
    for i, scene in enumerate(SCENES):
        for j, level in enumerate(levels):
            ax = axes[i, j]
            for label in labels:
                ax.plot(T_CURVE, curves[(scene, level, label)], label=label)
            ax.set_title(f"{scene}, {level} wind")
            ax.grid(alpha=0.3)
        axes[i, 0].set_ylabel("mean H(b) [bits]")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_entropy_vs_time.png", dpi=200)


if __name__ == "__main__":
    main()
