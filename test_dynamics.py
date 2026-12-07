import numpy as np

from dynamics import (DT, K_P, WIND_LEVELS, Wind, WindKF, blur_px, drone_step,
                      hover_command, simulate_hover)


def test_drone_moves_with_command_plus_wind():
    x = drone_step(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0]))
    np.testing.assert_allclose(x, [DT, 2 * DT, 0.0])


def test_wind_has_requested_mean_and_gust_std():
    wind = Wind(mean=(2.0, 0.0, 0.0), sigma=0.8)
    rng = np.random.default_rng(0)
    w, samples = wind.initial(rng), []
    for _ in range(100_000):
        w = wind.step(w, rng)
        samples.append(w)
    samples = np.array(samples)
    assert abs(samples[:, 0].mean() - 2.0) < 0.05
    assert abs(samples[:, 0].std() - 0.8) < 0.05
    assert np.all(samples[:, 2] == 0.0)                      # horizontal wind only


def test_kf_learns_a_constant_wind():
    w_true = np.array([2.0, -1.0, 0.0])
    rng = np.random.default_rng(1)
    x, kf = np.zeros(3), WindKF(np.zeros(3), q_wind=1e-4)
    for _ in range(300):                                      # 30 s
        u = np.zeros(3)
        x = drone_step(x, u, w_true)
        kf.predict(u)
        kf.update(x + 0.1 * rng.standard_normal(3))
    np.testing.assert_allclose(kf.w_hat, w_true, atol=0.1)


def test_compensation_removes_steady_state_offset():
    steady = Wind(mean=(2.0, 0.0, 0.0), sigma=0.0)
    x_ref = np.array([0.0, 0.0, 2.5])
    final = {}
    for comp in (False, True):
        h = simulate_hover(steady, comp, x_ref, T=40.0)
        final[comp] = np.linalg.norm(h["x"][-100:] - x_ref, axis=1).mean()
    assert abs(final[False] - 2.0 / K_P) < 0.1                # P control alone: offset w_bar / K_P
    assert final[True] < 0.1                                  # feed-forward of w_hat removes it


def test_hover_command_respects_speed_limit():
    u = hover_command(np.zeros(3), np.array([10.0, 0, 0]), np.zeros(3), compensate=True)
    assert np.linalg.norm(u) <= 5.0 + 1e-9


def test_blur_grows_with_gust_not_with_steady_wind():
    wind = WIND_LEVELS["gusty"]
    assert blur_px(wind.mean, wind) == 0.0
    gust = np.array(wind.mean) + np.array([1.0, 0, 0])
    assert np.isclose(blur_px(np.array(wind.mean) + 2 * np.array([1.0, 0, 0]), wind),
                      2 * blur_px(gust, wind))
