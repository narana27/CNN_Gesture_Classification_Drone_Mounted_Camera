import numpy as np
import pytest

from target import (BETA_MAX, PERSON_SIGMA_V, PersonKF, SensorModel, belief_update,
                    effective_range, entropy, hand_position, person_step, viewing_angle)


@pytest.fixture(scope="module")
def sensor():
    return SensorModel()


def test_likelihood_rows_are_distributions_everywhere(sensor):
    for d, blur in [(1.0, 0), (2.5, 3.0), (7.0, 7.5), (20.0, 15.0)]:
        lik = sensor.likelihood(d, blur)
        assert lik.shape == (5, 5)
        np.testing.assert_allclose(lik.sum(axis=1), 1.0)
        assert lik.min() > 0                                   # smoothing: nothing is impossible


def test_likelihood_interpolates_between_grid_points(sensor):
    mid = sensor.likelihood(2.5, 0)                            # halfway between 2 m and 3 m
    np.testing.assert_allclose(mid, 0.5 * (sensor.table[2, 0] + sensor.table[3, 0]))


def test_sensor_gets_worse_with_range_and_blur(sensor):
    acc = lambda d, b: np.trace(sensor.likelihood(d, b)) / 5
    assert acc(2.0, 0) > acc(8.0, 0)
    assert acc(4.0, 0) > acc(4.0, 8)
    assert acc(30.0, 20) == acc(10.0, 8)                       # clamped to the measured grid


def test_belief_update_is_bayes_rule():
    lik = np.full((5, 5), 0.1) + 0.5 * np.eye(5)
    b = belief_update(np.full(5, 0.2), 3, lik)
    np.testing.assert_allclose(b, lik[:, 3] / lik[:, 3].sum())
    assert b.argmax() == 3


@pytest.mark.parametrize("g", range(5))
def test_close_readings_identify_the_gesture(sensor, g):
    rng = np.random.default_rng(g)
    b = np.full(5, 0.2)
    for _ in range(10):
        b = belief_update(b, sensor.measure(g, 2.0, 0.0, rng), sensor.likelihood(2.0, 0.0))
    assert b.argmax() == g and b.max() > 0.9


def test_entropy_limits():
    assert entropy(np.full(5, 0.2)) == pytest.approx(np.log2(5))
    assert entropy(np.array([1.0, 0, 0, 0, 0])) == 0.0


def test_person_walks_at_requested_speed():
    rng = np.random.default_rng(0)
    p, v, h, vs = np.zeros(2), np.zeros(2), 0.0, []
    for _ in range(50_000):
        p, v, h = person_step(p, v, h, rng)
        vs.append(v)
    assert abs(np.std(vs) - PERSON_SIGMA_V) < 0.05
    assert hand_position(p)[2] == pytest.approx(1.3)


def test_person_kf_tracks_a_walking_person():
    rng = np.random.default_rng(1)
    p, v, h = np.zeros(2), np.zeros(2), 0.0
    kf, errs = PersonKF(p), []
    for _ in range(300):
        p, v, h = person_step(p, v, h, rng)
        kf.predict()
        kf.update(p + 0.2 * rng.standard_normal(2))
        errs.append(np.linalg.norm(kf.p_hat - p))
    assert np.mean(errs[100:]) < 0.2


def test_viewing_angle_and_foreshortening():
    hand = np.array([0.0, 0.0, 1.3])
    assert viewing_angle(hand, 0.0, [3.0, 0.0, 1.3]) == pytest.approx(0.0)          # head-on
    assert viewing_angle(hand, 0.0, [0.0, 3.0, 1.3]) == pytest.approx(np.pi / 2)    # side-on
    assert effective_range(3.0, 0.0) == pytest.approx(3.0)
    assert effective_range(3.0, np.radians(60)) == pytest.approx(6.0)               # cos 60 = 1/2
    assert effective_range(3.0, BETA_MAX + 0.01) == np.inf
