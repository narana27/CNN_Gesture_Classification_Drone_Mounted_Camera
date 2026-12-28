"""Compare confidence cutoffs for the 5-class model and the 6-class model with 'no_gesture'.

A hand is accepted as a command if the top class is a gesture and its softmax probability
reaches the cutoff. Both models see the same test crops, at close range without blur.

Run from the project root:  python -m cnn.cutoffs
Writes results/cutoffs.csv and results/fig_cutoffs.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from cnn.make_crops import CLASSES
from cnn.no_gesture import CLASSES_NG, INDEX_NG
from cnn.train import EVAL_TF, OUT, OUT_NG, Crops, build_model

CUTOFFS = [0.0, 0.5, 0.9, 0.99, 0.999]
RESULTS = Path("results")
MODELS = {"5 classes": (CLASSES, OUT), "6 classes (no_gesture)": (CLASSES_NG, OUT_NG)}


def cutoff_rates(probs, labels, cutoff):
    """
    false_pos: fraction of no-gesture hands accepted as a command
    correct:   fraction of real gestures accepted as the right command
    wrong:     fraction of real gestures accepted as a wrong command
    """
    pred = probs.argmax(axis=1)
    accepted = (pred < len(CLASSES)) & (probs.max(axis=1) >= cutoff)
    real = labels < len(CLASSES)
    return {"false_pos": float(accepted[~real].mean()),
            "correct": float((accepted & (pred == labels))[real].mean()),
            "wrong": float((accepted & (pred != labels))[real].mean())}


@torch.no_grad()
def predict_probs(classes, ckpt_dir, loader, dev):
    """Softmax probabilities of a trained model for every image, and the true labels."""
    model = build_model(pretrained=False, classes=classes)
    model.load_state_dict(torch.load(ckpt_dir / "gesture_resnet18.pt", map_location="cpu"))
    model.to(dev).eval()
    batches = [(model(x.to(dev)).softmax(dim=1).cpu().numpy(), y.numpy()) for x, y in loader]
    return tuple(np.concatenate(part) for part in zip(*batches))


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    test = DataLoader(Crops("test", EVAL_TF, INDEX_NG, CLASSES_NG), batch_size=128)

    rows = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (classes, ckpt_dir) in MODELS.items():
        probs, labels = predict_probs(classes, ckpt_dir, test, dev)
        print(f"{name}:  {(labels < len(CLASSES)).sum()} gestures, {(labels >= len(CLASSES)).sum()} no-gesture hands")
        for c in CUTOFFS:
            r = cutoff_rates(probs, labels, c)
            rows.append({"model": name, "cutoff": c, **r})
            print(f"  cutoff {c:<5}  false positives {r['false_pos']:6.1%}   "
                  f"correct {r['correct']:6.1%}   wrong {r['wrong']:6.2%}")
        curve = [cutoff_rates(probs, labels, c) for c in 1 - np.logspace(0, -5, 200)]
        ax.plot([100 * r["false_pos"] for r in curve], [100 * r["correct"] for r in curve], label=name)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "cutoffs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ax.set_xlabel("no-gesture hands accepted as a command [%]")
    ax.set_ylabel("real gestures read correctly [%]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_cutoffs.png", dpi=200)


if __name__ == "__main__":
    main()
