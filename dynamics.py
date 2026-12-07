"""Quadrotor kinematics in wind, wind-estimating Kalman filter, and hover control.

Model (Delta t = DT):
    drone:  x_{k+1} = x_k + (u_k + w_k) DT                    u = commanded air velocity
    wind:   w_{k+1} = w_bar + a (w_k - w_bar) + eta_k,         eta_k ~ N(0, q I),  a = exp(-DT / tau)
    sensor: y_k     = x_k + v_k,                               v_k ~ N(0, SIGMA_MEAS^2 I)
The KF estimates s = [x, w] without knowing w_bar (it models the wind as a random walk).

Run from the project root:  python -m dynamics      -> results/fig_wind_drift.png
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drone_sensor import alpha

DT = 0.1            # time step [s]
K_P = 1.0           # position gain [1/s]: velocity command per metre of error
V_MAX = 5.0         # max commanded air speed [m/s]
SIGMA_MEAS = 0.1    # position measurement noise (GPS / optical flow) [m]
T_EXP = 1 / 60      # camera exposure time [s]
K_OMEGA = 0.3       # attitude jitter rate per m/s of gust [rad/s per m/s]
HORIZONTAL = np.array([1.0, 1.0, 0.0])   # wind blows in the horizontal plane only


@dataclass(frozen=True)
class Wind:
    """First-order Gauss-Markov wind: mean w_bar, gust std sigma, correlation time tau."""
    mean: tuple
    sigma: float
    tau: float = 2.0

    @property
    def a(self):
        return np.exp(-DT / self.tau)

    @property
    def q(self):
        """Per-step gust variance that keeps the stationary std equal to sigma."""
        return self.sigma**2 * (1 - self.a**2)

    def initial(self, rng):
        return np.asarray(self.mean, float) + self.sigma * rng.standard_normal(3) * HORIZONTAL

    def step(self, w, rng):
        w_bar = np.asarray(self.mean, float)
        return w_bar + self.a * (w - w_bar) + np.sqrt(self.q) * rng.standard_normal(3) * HORIZONTAL


WIND_LEVELS = {
    "calm":     Wind(mean=(0.0, 0.0, 0.0), sigma=0.15),
    "moderate": Wind(mean=(1.5, 0.0, 0.0), sigma=0.6),
    "gusty":    Wind(mean=(3.0, 0.0, 0.0), sigma=1.5),
}


def drone_step(x, u, w):
    """The drone moves with its commanded air velocity plus the wind."""
    return x + (u + w) * DT


class WindKF:
    """Kalman filter on s = [x (3), w (3)] from noisy position measurements."""

    def __init__(self, x0, q_wind, sigma_meas=SIGMA_MEAS, q_pos=1e-4):
        I, Z = np.eye(3), np.zeros((3, 3))
        self.F = np.block([[I, DT * I], [Z, I]])     # x += w DT ; w is a random walk
        self.B = np.vstack([DT * I, Z])              # x += u DT
        self.H = np.hstack([I, Z])                   # only position is measured
        self.Q = np.diag([q_pos] * 3 + [q_wind] * 3)
        self.R = sigma_meas**2 * I
        self.s = np.concatenate([x0, np.zeros(3)])   # no prior knowledge of the wind
        self.P = np.diag([sigma_meas**2] * 3 + [4.0] * 3)

    @property
    def x_hat(self):
        return self.s[:3]

    @property
    def w_hat(self):
        return self.s[3:]

    def predict(self, u):
        self.s = self.F @ self.s + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, y):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (y - self.H @ self.s)
        self.P = (np.eye(6) - K @ self.H) @ self.P


def hover_command(x_hat, w_hat, x_ref, compensate):
    """P control toward x_ref, minus the estimated wind if compensating. Speed-limited."""
    u = K_P * (np.asarray(x_ref) - x_hat) - (w_hat if compensate else 0.0)
    speed = np.linalg.norm(u)
    return u if speed <= V_MAX else u * V_MAX / speed


def blur_px(w, wind):
    """
    Motion blur on the sensor [px]. Gusts (the wind's deviation from its mean) make the attitude
    controller jitter at rate omega = K_OMEGA |w - w_bar|; during the exposure the image sweeps
    alpha * omega * T_EXP pixels. A steady wind only tilts the drone steadily: no blur.
    """
    return alpha * T_EXP * K_OMEGA * np.linalg.norm(np.asarray(w) - np.asarray(wind.mean))


def simulate_hover(wind, compensate, x_ref=(0.0, 0.0, 2.5), T=60.0, seed=0):
    """Hold position at x_ref in the given wind. Returns time histories."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x_ref, float).copy()
    w = wind.initial(rng)
    kf = WindKF(x, q_wind=max(wind.q, 1e-4))
    hist = {k: [] for k in ("t", "x", "x_hat", "w", "w_hat", "blur")}
    for k in range(int(T / DT)):
        u = hover_command(kf.x_hat, kf.w_hat, x_ref, compensate)
        x = drone_step(x, u, w)
        w = wind.step(w, rng)
        kf.predict(u)
        kf.update(x + SIGMA_MEAS * rng.standard_normal(3))
        for key, val in (("t", k * DT), ("x", x), ("x_hat", kf.x_hat), ("w", w),
                         ("w_hat", kf.w_hat), ("blur", blur_px(w, wind))):
            hist[key].append(np.copy(val))
    return {key: np.array(val) for key, val in hist.items()}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_ref = np.array([0.0, 0.0, 2.5])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for col, level in enumerate(["moderate", "gusty"]):
        wind = WIND_LEVELS[level]
        for compensate, style in [(False, "tab:red"), (True, "tab:blue")]:
            h = simulate_hover(wind, compensate, x_ref)
            err = np.linalg.norm(h["x"] - x_ref, axis=1)
            label = "with wind compensation" if compensate else "without compensation"
            axes[0, col].plot(h["t"], err, color=style, label=f"{label}  (mean {err.mean():.2f} m)")
        axes[1, col].plot(h["t"], h["w"][:, 0], "k", lw=1, label="true wind $w_x$")
        axes[1, col].plot(h["t"], h["w_hat"][:, 0], "tab:blue", label=r"KF estimate $\hat w_x$")
        axes[0, col].set_title(f"{level} wind: mean {wind.mean[0]} m/s, gust std {wind.sigma} m/s")
        axes[0, col].set_ylabel("position error [m]")
        axes[1, col].set_ylabel("wind [m/s]")
        axes[1, col].set_xlabel("time [s]")
        for ax in axes[:, col]:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/fig_wind_drift.png", dpi=200)


if __name__ == "__main__":
    main()
