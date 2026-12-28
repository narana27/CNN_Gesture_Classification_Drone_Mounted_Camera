"""Add HaGRID's 'no_gesture' hands (the resting hand in many photos) as a sixth class.

Run from the project root after cnn.make_crops:  python -m cnn.no_gesture
Writes data/crops/no_gesture/<image_id>.jpg and data/crops/index_no_gesture.csv. The 5-class
index.csv is only read. Each hand goes to the split its person already has, so both models are
tested on the same people and nobody appears in two splits.
"""
import csv
import json
from pathlib import Path

from cnn.make_crops import CLASSES, DST, NO_GESTURE, SRC, find_box, save_hand_crop

CLASSES_NG = CLASSES + [NO_GESTURE]     # last, so the gesture indices do not change
INDEX_NG = Path("data/crops/index_no_gesture.csv")


def add_no_gesture(gesture_rows, hands):
    """Gesture rows plus the no-gesture hands, each in its person's split (dropped if unknown)."""
    split = {r["user_id"]: r["split"] for r in gesture_rows}
    return gesture_rows + [{**h, "split": split[h["user_id"]]} for h in hands if h["user_id"] in split]


def main():
    with open(DST / "index.csv") as f:
        gesture_rows = list(csv.DictReader(f))
    (DST / NO_GESTURE).mkdir(parents=True, exist_ok=True)

    hands = []
    for label in CLASSES:
        anns = json.loads((SRC / "ann_train_val" / f"{label}.json").read_text())
        for img_path in sorted((SRC / "hagrid_30k" / f"train_val_{label}").glob("*.jpg")):
            ann = anns.get(img_path.stem)
            box = find_box(ann, NO_GESTURE) if ann else None
            if box is None:
                continue
            out = DST / NO_GESTURE / img_path.name
            save_hand_crop(img_path, box, out)
            hands.append({"path": str(out), "label": NO_GESTURE, "user_id": ann["user_id"]})

    rows = add_no_gesture(gesture_rows, hands)
    with open(INDEX_NG, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "user_id", "split"])
        writer.writeheader()
        writer.writerows(rows)

    added = rows[len(gesture_rows):]
    counts = {s: sum(r["split"] == s for r in added) for s in ("train", "val", "test")}
    print(f"{len(added)} no-gesture crops, {len(hands) - len(added)} dropped, per split: {counts}")


if __name__ == "__main__":
    main()
