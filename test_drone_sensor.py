import numpy as np
import pytest

from drone_sensor import (MOVES, alpha, blocked_cells, exact_found_curve, markov_step,
                          n50, p_detect, p_stay, predict, sense_map, w_target, xs_g, ys_g)

OBSTACLES = [(10, 20, -5, 5, 15), (-25, -15, 10, 25, 8), (-12, -5, -5, 5, 3)]


def cell_of(x, y):
    """Grid index (i, j) of the cell centered at (x, y)."""
    return int(np.argmin(np.abs(ys_g - y))), int(np.argmin(np.abs(xs_g - x)))


def transition_reference(belief, blocked):
    """Brute-force one Markov step by enumerating every cell's outcomes."""
    out = np.zeros_like(belief)
    q = (1 - p_stay) / 4
    n_i, n_j = belief.shape
    for i in range(n_i):
        for j in range(n_j):
            if blocked[i, j]:
                continue
            out[i, j] += p_stay * belief[i, j]
            for di, dj in MOVES:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_i and 0 <= nj < n_j and not blocked[ni, nj]:
                    out[ni, nj] += q * belief[i, j]
                else:
                    out[i, j] += q * belief[i, j]
    return out / out.sum()


@pytest.fixture
def blocked():
    return blocked_cells(OBSTACLES)


def test_blocked_cells_shape_and_contents(blocked):
    assert blocked.shape == (len(ys_g), len(xs_g))
    assert blocked[cell_of(-20, 20)]        # inside building 2
    assert blocked[cell_of(15, 0)]          # inside building 1
    assert not blocked[cell_of(0, 0)]       # open ground
    assert not blocked[cell_of(-20, 30)]    # just north of building 2


def test_markov_step_never_enters_building(blocked):
    rng = np.random.default_rng(0)
    cell = cell_of(-20, 28)                 # open cell right next to building 2
    for _ in range(5000):
        cell = markov_step(cell, rng, blocked)
        assert not blocked[cell]
        assert 0 <= cell[0] < len(ys_g) and 0 <= cell[1] < len(xs_g)


def test_markov_step_mask_only_blocks_building_moves(blocked):
    start = cell_of(-20, 26)                # building 2 cell (-20, 24) is directly south
    south = cell_of(-20, 24)
    assert blocked[south]
    rng = np.random.default_rng(0)
    unmasked = {markov_step(start, rng) for _ in range(2000)}
    masked = {markov_step(start, rng, blocked) for _ in range(2000)}
    assert south in unmasked                # no mask: free to step into the building
    assert south not in masked
    assert masked == unmasked - {south}     # every other move is unchanged


@pytest.mark.parametrize("use_mask", [False, True])
def test_predict_matches_brute_force_transition(blocked, use_mask):
    mask = blocked if use_mask else np.zeros_like(blocked)
    rng = np.random.default_rng(3)
    belief = rng.random(blocked.shape)
    belief[mask] = 0.0
    belief /= belief.sum()
    got = predict(belief, blocked if use_mask else None)
    np.testing.assert_allclose(got, transition_reference(belief, mask), atol=1e-12)


def test_predict_keeps_buildings_empty_and_normalized(blocked):
    belief = np.ones(blocked.shape)         # deliberately includes blocked cells
    for _ in range(50):
        belief = predict(belief, blocked)
        assert belief[blocked].sum() == 0.0
        assert belief.sum() == pytest.approx(1.0)


def test_sense_map_never_sees_inside_buildings(blocked):
    V, Pd = sense_map(np.array([-20.0, 20.0, 30.0]), 0, 0, 0, OBSTACLES, 0.004)
    assert V.shape == blocked.shape
    assert not V[blocked].any()
    assert V.any()
    assert np.all(Pd[~V] == 0.0)


def uniform_prior(blocked):
    prior = np.where(blocked, 0.0, 1.0)
    return prior / prior.sum()


def test_exact_found_curve_no_sensing_is_zero(blocked):
    n = 20
    V_list = [np.zeros(blocked.shape, dtype=bool)] * n
    Pd_list = [np.ones(blocked.shape)] * n
    np.testing.assert_allclose(exact_found_curve(uniform_prior(blocked), V_list, Pd_list, blocked),
                               0.0, atol=1e-12)


def test_exact_found_curve_full_coverage_is_geometric(blocked):
    # every cell visible with the same Pd: motion is irrelevant, P(found by k) = 1 - (1 - p)^(k+1)
    p, n = 0.3, 25
    V_list = [np.ones(blocked.shape, dtype=bool)] * n
    Pd_list = [np.full(blocked.shape, p)] * n
    curve = exact_found_curve(uniform_prior(blocked), V_list, Pd_list, blocked)
    np.testing.assert_allclose(curve, 1 - (1 - p) ** np.arange(1, n + 1), atol=1e-12)


def test_exact_found_curve_certain_detection_saturates(blocked):
    V_list = [np.ones(blocked.shape, dtype=bool)] * 3
    Pd_list = [np.ones(blocked.shape)] * 3
    np.testing.assert_allclose(exact_found_curve(uniform_prior(blocked), V_list, Pd_list, blocked), 1.0)


def test_exact_found_curve_matches_monte_carlo(blocked):
    # half the grid visible each step, with Pd varying in space and time
    rng = np.random.default_rng(7)
    n, runs = 30, 4000
    V_list = [rng.random(blocked.shape) < 0.5 for _ in range(n)]
    Pd_list = [rng.random(blocked.shape) * 0.2 for _ in range(n)]
    prior = uniform_prior(blocked)
    exact = exact_found_curve(prior, V_list, Pd_list, blocked)[-1]

    free = np.argwhere(~blocked)
    found = 0
    for s in range(runs):
        r = np.random.default_rng(s)
        cell = tuple(free[r.integers(len(free))])
        for V, Pd in zip(V_list, Pd_list):
            cell = markov_step(cell, r, blocked)
            if V[cell] and r.random() < Pd[cell]:
                found += 1
                break
    se = np.sqrt(exact * (1 - exact) / runs)
    assert abs(found / runs - exact) < 4 * se


def test_p_detect_default_size_unchanged():
    assert p_detect([0, 0, 30], (0, 0)) == p_detect([0, 0, 30], (0, 0), w=w_target)


def test_p_detect_increases_with_target_size():
    pds = [p_detect([0, 0, 40], (0, 0), w=w) for w in (0.3, 0.5, 1.0, 1.8)]
    assert all(a < b for a, b in zip(pds, pds[1:]))


@pytest.mark.parametrize("w", [0.3, 0.5, 1.8])
def test_p_detect_half_range_scales_with_size(w):
    # P0 = 0.5 exactly when n_px = 2 * n50, i.e. at range d50 = alpha * w / (2 * n50)
    d50 = alpha * w / (2 * n50)
    assert p_detect([0, 0, d50], (0, 0), w=w) == pytest.approx(0.5)
