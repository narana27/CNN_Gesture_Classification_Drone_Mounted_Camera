import csv

import numpy as np
import torch
from PIL import Image

from cnn.cutoffs import cutoff_rates
from cnn.make_crops import CLASSES, CROP_PX, NO_GESTURE, save_hand_crop
from cnn.no_gesture import CLASSES_NG, add_no_gesture
from cnn.train import EVAL_TF, Crops, build_model, confusion


def _row(path, label, user, split=None):
    row = {"path": path, "label": label, "user_id": user}
    return row if split is None else {**row, "split": split}


def test_no_gesture_is_added_after_the_five_gestures():
    assert CLASSES_NG[:len(CLASSES)] == CLASSES          # gesture indices stay the same
    assert CLASSES_NG[len(CLASSES):] == [NO_GESTURE]


def test_no_gesture_hand_goes_to_the_split_of_its_person():
    gestures = [_row("a", "palm", "u1", "train"), _row("b", "fist", "u2", "test")]
    rows = add_no_gesture(gestures, [_row("c", NO_GESTURE, "u2"), _row("d", NO_GESTURE, "u1")])
    assert rows[:2] == gestures
    assert [(r["path"], r["split"]) for r in rows[2:]] == [("c", "test"), ("d", "train")]


def test_no_gesture_hand_of_a_person_without_a_split_is_dropped():
    gestures = [_row("a", "palm", "u1", "train")]
    assert add_no_gesture(gestures, [_row("c", NO_GESTURE, "stranger")]) == gestures


def test_saved_crop_has_the_cnn_input_size(tmp_path):
    src, out = tmp_path / "photo.jpg", tmp_path / "crop.jpg"
    Image.new("RGB", (512, 384)).save(src)
    save_hand_crop(src, [0.4, 0.4, 0.1, 0.2], out)
    with Image.open(out) as img:
        assert img.size == (CROP_PX, CROP_PX)


def test_model_has_one_output_per_given_class():
    model = build_model(pretrained=False, classes=CLASSES_NG).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, CROP_PX, CROP_PX)).shape == (1, 6)


def test_dataset_labels_no_gesture_as_the_last_class(tmp_path):
    img, index = tmp_path / "a.jpg", tmp_path / "index.csv"
    Image.new("RGB", (CROP_PX, CROP_PX)).save(img)
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "user_id", "split"])
        w.writeheader()
        w.writerow(_row(str(img), NO_GESTURE, "u1", "test"))
    _, y = Crops("test", EVAL_TF, index=index, classes=CLASSES_NG)[0]
    assert y == 5


def test_confusion_has_a_row_for_no_gesture():
    class AlwaysPalm(torch.nn.Module):
        def forward(self, x):
            return torch.eye(6)[[0] * len(x)]
    conf = confusion(AlwaysPalm(), [(torch.zeros(1, 3, 4, 4), torch.tensor([5]))],
                     torch.device("cpu"), classes=CLASSES_NG)
    assert conf.shape == (6, 6)
    assert conf[5, 0] == 1


def test_cutoff_counts_false_positives_and_correct_wrong_commands():
    labels = np.array([0, 0, 1, 5, 5])
    probs = np.array([[.95, .05, 0, 0, 0, 0],      # palm read as palm, confident
                      [.60, .40, 0, 0, 0, 0],      # palm read as palm, unsure
                      [.92, .08, 0, 0, 0, 0],      # fist read as palm, confident
                      [.91, .09, 0, 0, 0, 0],      # no gesture read as palm, confident
                      [.01, 0, 0, 0, 0, .99]])     # no gesture recognized as no gesture
    low, high = cutoff_rates(probs, labels, 0.0), cutoff_rates(probs, labels, 0.9)
    assert low == {"false_pos": 0.5, "correct": 2 / 3, "wrong": 1 / 3}
    assert high == {"false_pos": 0.5, "correct": 1 / 3, "wrong": 1 / 3}


def test_five_class_model_always_accepts_no_gesture_without_a_cutoff():
    probs = np.array([[.3, .2, .2, .2, .1], [1., 0, 0, 0, 0]])
    assert cutoff_rates(probs, np.array([5, 0]), 0.0)["false_pos"] == 1.0
