import numpy as np

from drone_sensor import los_visible
from dynamics import WIND_LEVELS
from sim import (CLEARANCE, PERSON_CLEAR, WALL_HEIGHT, candidate_viewpoints, hand_visible, inside_any,
                 min_altitude, random_walls, run_episode)
from target import hand_position

WALL = [(1.0, 1.5, -2.0, 2.0, WALL_HEIGHT)]          # 0.5 m thick wall across the x-axis at x = 1-1.5 m


def los_loop(cam, tgt, obstacles, n_steps=200):
    """The original midterm loop, kept here as the reference for the vectorized version."""
    cam, tgt = np.asarray(cam, float), np.asarray(tgt, float)
    for t in np.linspace(0, 1, n_steps):
        q = cam + t * (tgt - cam)
        for (x0, x1, y0, y1, z1) in obstacles:
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and q[2] <= z1:
                return False
    return True


def test_vectorized_los_matches_midterm_loop():
    rng = np.random.default_rng(0)
    for k in range(300):
        walls = random_walls(np.random.default_rng(k))
        cam = np.r_[rng.uniform(-8, 8, 2), rng.uniform(0.5, 4)]
        tgt = np.r_[rng.uniform(-8, 8, 2), rng.uniform(0, 2)]
        assert los_visible(cam, tgt, walls) == los_loop(cam, tgt, walls)


def test_no_obstacles_always_visible():
    assert los_visible([0, 0, 2.5], [5, 0, 1.3], [])


def test_wall_blocks_low_view_but_not_from_above_it():
    hand = hand_position(np.zeros(2))
    # palm faces +x (heading 0); drone 3 m in front, wall 1-1.5 m in front of the hand
    low, high = np.array([3.0, 0.0, 2.5]), np.array([3.0, 0.0, 6.0])
    assert hand_visible(low, hand, 0.0)                  # open field: seen
    assert not hand_visible(low, hand, 0.0, WALL)        # line of sight passes through the wall
    assert los_visible(high, hand, WALL)                 # from 6 m it clears the 2 m wall top


def test_wall_avoided_by_flying_around_it():
    hand = hand_position(np.zeros(2))
    beside = np.array([3.0 * np.cos(1.2), 3.0 * np.sin(1.2), 2.5])   # 69 deg to the side: ray passes the wall end
    assert hand_visible(beside, hand, 0.0, WALL)


def test_random_walls_reproducible_and_keep_start_clear():
    for seed in range(50):
        a, b = random_walls(np.random.default_rng(seed)), random_walls(np.random.default_rng(seed))
        assert a == b
        assert not inside_any(np.zeros(2), a, PERSON_CLEAR)
        assert all(w[4] == WALL_HEIGHT for w in a)


def test_planner_candidates_fly_above_walls():
    alt_min = min_altitude(WALL)
    assert alt_min >= WALL_HEIGHT + CLEARANCE
    assert all(ac >= alt_min for _, _, ac in candidate_viewpoints(3.0, 0.0, 2.0, 0.0, alt_min))


def test_drone_above_walls_and_person_outside_walls_during_episode():
    for policy, kw in (("fixed", {"r_fix": 5.0}), ("active", {})):
        res = run_episode(policy, WIND_LEVELS["gusty"], seed=3, record=True, walls=True, **kw)
        log = res["log"]
        walls = [tuple(w) for w in log["walls"]]
        assert len(walls) > 0
        assert all(not inside_any(p, walls) for p in log["p"])
        under = [inside_any(x[:2], walls) and x[2] <= WALL_HEIGHT for x in log["x"]]
        assert not any(under)


def test_walls_flag_off_matches_open_field():
    a = run_episode("active", WIND_LEVELS["calm"], seed=5)
    b = run_episode("active", WIND_LEVELS["calm"], seed=5, walls=False)
    assert a == b
