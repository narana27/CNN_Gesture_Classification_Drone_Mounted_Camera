"""Fine-tune an ImageNet-pretrained ResNet18 on the hand crops.

Run from the project root:  python -m cnn.train          (10 epochs by default)
Reads data/crops/index.csv. Writes data/checkpoints/: the best weights (by val accuracy),
history.json (for the training-curve figure) and test_confusion.npy.
With --no-gesture it trains the 6-class model (run cnn.no_gesture first) and writes to
data/checkpoints_no_gesture/ instead, so the 5-class model used by the simulation is kept.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from cnn.make_crops import CLASSES, CROP_PX
from cnn.no_gesture import CLASSES_NG, INDEX_NG

INDEX = Path("data/crops/index.csv")
OUT = Path("data/checkpoints")
OUT_NG = Path("data/checkpoints_no_gesture")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet stats: the pretrained weights expect them

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(CROP_PX, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),   # left vs. right hand: same gesture
    transforms.RandomRotation(15),       # small tilts only: flipping upside down turns 'like' into 'dislike'
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Crops(Dataset):
    """The crops of one split ('train', 'val' or 'test') listed in index.csv."""

    def __init__(self, split, tf, index=INDEX, classes=CLASSES):
        with open(index) as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.paths = [r["path"] for r in rows]
        self.labels = [classes.index(r["label"]) for r in rows]
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.tf(img.convert("RGB")), self.labels[i]


def build_model(pretrained=True, classes=CLASSES):
    """ResNet18 with its 1000-class ImageNet head swapped for one output per gesture class."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    return model


@torch.no_grad()
def confusion(model, loader, dev, classes=CLASSES):
    """Confusion matrix: rows = true gesture g, columns = predicted z."""
    model.eval()
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    for x, y in loader:
        pred = model(x.to(dev)).argmax(dim=1).cpu().numpy()
        np.add.at(conf, (y.numpy(), pred), 1)
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-gesture", action="store_true", help="train the 6-class model")
    args = ap.parse_args()
    classes, index, out = (CLASSES_NG, INDEX_NG, OUT_NG) if args.no_gesture else (CLASSES, INDEX, OUT)

    torch.manual_seed(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train = DataLoader(Crops("train", TRAIN_TF, index, classes), batch_size=args.batch, shuffle=True)
    val = DataLoader(Crops("val", EVAL_TF, index, classes), batch_size=128)
    test = DataLoader(Crops("test", EVAL_TF, index, classes), batch_size=128)

    model = build_model(classes=classes).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "gesture_resnet18.pt"

    history, best = [], 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y in train:
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        sched.step()
        conf = confusion(model, val, dev, classes)
        val_acc = float(np.trace(conf) / conf.sum())
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_acc": val_acc})
        print(f"epoch {epoch:2d}  train loss {loss_sum / n:.3f}  val acc {val_acc:.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), ckpt)
        (out / "history.json").write_text(json.dumps(history, indent=1))

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    conf = confusion(model, test, dev, classes)
    np.save(out / "test_confusion.npy", conf)
    print(f"best val acc {best:.3f}   test acc {np.trace(conf) / conf.sum():.3f}")
    print("test confusion (rows = true, cols = predicted):", classes)
    print(conf)


if __name__ == "__main__":
    main()