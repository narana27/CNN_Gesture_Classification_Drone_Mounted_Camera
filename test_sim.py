import numpy as np
import pytest

from dynamics import WIND_LEVELS
from sim import hand_visible, mutual_information, run_episode, setpoint
from target import SensorModel, entropy


@pytest.fixture(scope="module")
def sensor():
    return SensorModel()


def test_useless_sensor_gives_no_information():
    b = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
    assert mutual_information(b, np.full((5, 5), 0.2)) == pytest.approx(0.0, abs=1e-12)


def test_perfect_sensor_removes_all_uncertainty():
    b = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
    assert mutual_information(b, np.eye(5)) == pytest.approx(entropy(b))


def test_closer_and_sharper_views_are_more_informative(sensor):
    b = np.full(5, 0.2)
    assert mutual_information(b, sensor.likelihood(2.0, 0)) > mutual_information(b, sensor.likelihood(8.0, 0))
    assert mutual_information(b, sensor.likelihood(5.0, 0)) > mutual_information(b, sensor.likelihood(5.0, 8))


def test_palm_visible_from_front_not_from_behind():
    hand = np.array([0.0, 0.0, 1.3])
    heading = 0.0                                             # person faces +x
    assert hand_visible(setpoint(hand, 4.0, 0.0, 2.5), hand, heading)          # in front
    assert not hand_visible(setpoint(hand, 4.0, np.pi, 2.5), hand, heading)    # behind


def test_episode_is_reproducible_and_well_formed(sensor):
    a = run_episode("active", WIND_LEVELS["calm"], seed=3, sensor=sensor)
    b = run_episode("active", WIND_LEVELS["calm"], seed=3, sensor=sensor)
    assert a == b
    assert 0 < a["t_decide"] <= 60.0
    assert 0.0 <= a["frac_visible"] <= 1.0


def test_active_planner_classifies_in_calm_wind(sensor):
    results = [run_episode("active", WIND_LEVELS["calm"], seed=s, sensor=sensor) for s in range(10)]
    assert np.mean([r["correct"] for r in results]) >= 0.9
