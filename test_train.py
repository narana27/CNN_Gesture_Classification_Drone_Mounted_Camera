import csv

import torch
from PIL import Image

from cnn.make_crops import CLASSES, CROP_PX
from cnn.train import EVAL_TF, Crops, build_model, confusion


def test_model_outputs_one_score_per_gesture():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, CROP_PX, CROP_PX))
    assert out.shape == (2, len(CLASSES))


def test_dataset_reads_only_its_split(tmp_path):
    img = tmp_path / "a.jpg"
    Image.new("RGB", (CROP_PX, CROP_PX)).save(img)
    index = tmp_path / "index.csv"
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "user_id", "split"])
        w.writeheader()
        w.writerow({"path": str(img), "label": "like", "user_id": "u1", "split": "train"})
        w.writerow({"path": str(img), "label": "fist", "user_id": "u2", "split": "test"})
    ds = Crops("train", EVAL_TF, index=index)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.shape == (3, CROP_PX, CROP_PX)
    assert CLASSES[y] == "like"


def test_confusion_counts_true_rows_and_predicted_columns():
    class AlwaysPalm(torch.nn.Module):
        def forward(self, x):
            scores = torch.zeros(len(x), len(CLASSES))
            scores[:, CLASSES.index("palm")] = 1.0
            return scores
    y = torch.tensor([CLASSES.index("fist"), CLASSES.index("palm")])
    conf = confusion(AlwaysPalm(), [(torch.zeros(2, 3, 4, 4), y)], torch.device("cpu"))
    assert conf.sum() == 2
    assert conf[CLASSES.index("fist"), CLASSES.index("palm")] == 1
    assert conf[CLASSES.index("palm"), CLASSES.index("palm")] == 1