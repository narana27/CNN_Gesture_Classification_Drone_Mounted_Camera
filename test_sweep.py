import numpy as np
from PIL import Image

from cnn.make_crops import CROP_PX
from cnn.sweep import degrade, motion_kernel, pixels_on_hand


def test_pixels_on_hand_matches_pinhole_model():
    assert abs(pixels_on_hand(2.0) - 459 * 0.18 / 2.0) < 1e-9       # ~41 px at 2 m
    assert pixels_on_hand(5.0) < pixels_on_hand(2.0)                # farther -> fewer pixels


def test_motion_kernel_conserves_light_and_zero_blur_is_identity():
    assert np.allclose(motion_kernel(0, 0.3), [[1.0]])
    for length, angle in [(2, 0.0), (5, 0.7), (8, np.pi / 2)]:
        assert np.isclose(motion_kernel(length, angle).sum(), 1.0)


def test_horizontal_kernel_spreads_over_its_length():
    k = motion_kernel(6, 0.0)
    assert np.isclose(k[k.shape[0] // 2].sum(), 1.0)                 # all weight on the center row
    x = np.arange(k.shape[1]) - k.shape[1] // 2
    var = (k.sum(axis=0) * x**2).sum()
    assert abs(var - 6**2 / 12) < 0.5                                # uniform smear of length 6


def test_degrade_keeps_cnn_size_and_removes_detail_with_range():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (CROP_PX, CROP_PX, 3), dtype=np.uint8))
    near = np.asarray(degrade(img, 1.0, 0, 0.0), dtype=float)
    far = np.asarray(degrade(img, 10.0, 0, 0.0), dtype=float)
    assert near.shape == far.shape == (CROP_PX, CROP_PX, 3)
    detail = lambda a: np.abs(np.diff(a, axis=1)).mean()            # pixel-to-pixel contrast
    assert detail(far) < detail(near)


def test_blur_removes_detail():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (CROP_PX, CROP_PX, 3), dtype=np.uint8))
    sharp = np.asarray(degrade(img, 2.0, 0, 0.0), dtype=float)
    blurred = np.asarray(degrade(img, 2.0, 6, 0.0), dtype=float)
    detail = lambda a: np.abs(np.diff(a, axis=1)).mean()
    assert detail(blurred) < detail(sharp)