from cnn.make_crops import find_box, split_by_user, square_crop_box


def test_crop_is_square_and_contains_the_hand():
    left, top, right, bottom = square_crop_box([0.4, 0.4, 0.1, 0.2], 512, 384)
    assert right - left == bottom - top
    assert left <= 0.4 * 512 and right >= 0.5 * 512        # hand's x-extent inside the crop
    assert top <= 0.4 * 384 and bottom >= 0.6 * 384        # hand's y-extent inside the crop


def test_crop_at_image_corner_stays_inside_image():
    left, top, right, bottom = square_crop_box([0.95, 0.0, 0.05, 0.1], 512, 384)
    assert 0 <= left and right <= 512 and 0 <= top and bottom <= 384
    assert right - left == bottom - top


def test_find_box_skips_no_gesture_hand():
    ann = {"bboxes": [[0.0, 0.0, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]], "labels": ["no_gesture", "palm"]}
    assert find_box(ann, "palm") == [0.5, 0.5, 0.1, 0.1]
    assert find_box(ann, "fist") is None


def test_split_puts_each_person_in_exactly_one_split():
    rows = [(f"user{i % 40}", f"img{i}") for i in range(200)]   # 40 people, 5 images each
    split = split_by_user([u for u, _ in rows])
    people = {s: {u for u, _ in rows if split[u] == s} for s in ("train", "val", "test")}
    assert not (people["train"] & people["val"])
    assert not (people["train"] & people["test"])
    assert not (people["val"] & people["test"])
    assert all(people.values())                                 # no split is empty