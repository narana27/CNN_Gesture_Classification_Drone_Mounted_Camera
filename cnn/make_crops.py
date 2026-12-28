"""Crop hands out of the HaGRID images and split them by person.

Run from the project root:  python -m cnn.make_crops
Writes data/crops/<class>/<image_id>.jpg and data/crops/index.csv
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["palm", "fist", "like", "dislike", "peace"]
NO_GESTURE = "no_gesture"   # HaGRID label of the hands that are not gesturing (see cnn/no_gesture.py)
SRC = Path("data/hagrid-sample-30k-384p")
DST = Path("data/crops")
CROP_PX = 128               # CNN input size [px]
PAD = 0.15                  # margin on each side, as a fraction of the box's longer side
SPLIT = (0.70, 0.15, 0.15)  # train / val / test fractions of PEOPLE, not images
SEED = 0


def square_crop_box(bbox, img_w, img_h, pad=PAD):
    """
    HaGRID box [x, y, w, h] (normalized, top-left origin) -> pixel box (left, top, right, bottom).
    Square so the resize to CROP_PX does not stretch the hand; padded so the fingers are not cut off;
    shifted (not shrunk) to stay inside the image.
    """
    x, y, w, h = bbox
    cx, cy = (x + w / 2) * img_w, (y + h / 2) * img_h
    side = int(round(min(max(w * img_w, h * img_h) * (1 + 2 * pad), img_w, img_h)))
    left = int(round(np.clip(cx - side / 2, 0, img_w - side)))
    top = int(round(np.clip(cy - side / 2, 0, img_h - side)))
    return left, top, left + side, top + side


def find_box(ann, label):
    """The box whose label matches the class. Images can also contain 'no_gesture' hands."""
    for box, lab in zip(ann["bboxes"], ann["labels"]):
        if lab == label:
            return box
    return None


def save_hand_crop(img_path, box, out):
    """Cut the hand box out of a photo and save it at the CNN input size."""
    with Image.open(img_path) as img:
        crop = img.convert("RGB").crop(square_crop_box(box, *img.size))
        crop.resize((CROP_PX, CROP_PX), Image.BILINEAR).save(out, quality=95)


def split_by_user(user_ids, fractions=SPLIT, seed=SEED):
    """Map each person to 'train', 'val' or 'test', so nobody appears in two splits."""
    users = sorted(set(user_ids))
    np.random.default_rng(seed).shuffle(users)
    n_train = int(fractions[0] * len(users))
    n_val = int(fractions[1] * len(users))
    return {u: "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for i, u in enumerate(users)}


def main():
    rows, skipped = [], 0
    for label in CLASSES:
        anns = json.loads((SRC / "ann_train_val" / f"{label}.json").read_text())
        (DST / label).mkdir(parents=True, exist_ok=True)
        for img_path in sorted((SRC / "hagrid_30k" / f"train_val_{label}").glob("*.jpg")):
            ann = anns.get(img_path.stem)          # the JSON covers all of HaGRID: look up by id
            box = find_box(ann, label) if ann else None
            if box is None:
                skipped += 1
                continue
            out = DST / label / img_path.name
            save_hand_crop(img_path, box, out)
            rows.append({"path": str(out), "label": label, "user_id": ann["user_id"]})

    split = split_by_user([r["user_id"] for r in rows])
    for r in rows:
        r["split"] = split[r["user_id"]]
    with open(DST / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "user_id", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"{len(rows)} crops, {skipped} skipped, {len(split)} people, images per split: {counts}")


if __name__ == "__main__":
    main()