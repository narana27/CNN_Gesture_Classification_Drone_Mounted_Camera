"""Target model: a walking person showing a hidden gesture, the CNN sensor model, and the
Bayes filter over gestures.

    person:   v_{k+1} = a v_k + eta_k  (Gauss-Markov walking velocity),  p_{k+1} = p_k + v_k DT
    gesture:  g ~ Uniform(CLASSES), constant during an episode
    sensor:   z_k ~ p(z | g, d_k, L_k), measured by cnn/sweep.py -> results/sensor_model.npz
    belief:   b_{k+1}(g)  is proportional to  p(z_k | g, d_k, L_k) b_k(g)   (only when the hand is in view)
"""
from pathlib import Path

import numpy as np

from dynamics import DT

HAND_HEIGHT = 1.3        # hand height above the ground [m]
PERSON_SIGMA_V = 0.5     # walking-speed std per axis [m/s]
PERSON_TAU = 3.0         # how long a walking direction persists [s]
HEADING_SIGMA = 0.3      # how fast the person turns (random walk) [rad / sqrt(s)]
BETA_MAX = np.radians(75)   # beyond this viewing angle the palm is edge-on: unreadable
SENSOR_MODEL = Path("results/sensor_model.npz")


# ----------------------------------------------------------------------------- person
def person_step(p, v, heading, rng, sigma_v=PERSON_SIGMA_V, tau=PERSON_TAU):
    """One step: move with the current velocity, let the velocity wander, and turn a little."""
    a = np.exp(-DT / tau)
    p = p + v * DT
    v = a * v + sigma_v * np.sqrt(1 - a**2) * rng.standard_normal(2)
    heading = heading + HEADING_SIGMA * np.sqrt(DT) * rng.standard_normal()
    return p, v, heading


def viewing_angle(hand, heading, camera):
    """Angle beta between the palm's normal (horizontal, along the person's heading) and the
    direction from the hand to the camera. beta = 0: palm faces the camera."""
    normal = np.array([np.cos(heading), np.sin(heading), 0.0])
    to_cam = np.asarray(camera, float) - hand
    return float(np.arccos(np.clip(normal @ to_cam / np.linalg.norm(to_cam), -1.0, 1.0)))


def effective_range(d, beta):
    """A palm seen at angle beta is foreshortened by cos(beta): it covers as many pixels as a
    palm facing the camera at range d / cos(beta). Infinite beyond BETA_MAX (unreadable)."""
    return d / np.cos(beta) if beta < BETA_MAX else np.inf


def hand_position(p):
    """3-D hand point the camera has to see, for a person standing at ground point p."""
    return np.array([p[0], p[1], HAND_HEIGHT])


class PersonKF:
    """Kalman filter on [position (2), velocity (2)] using the same walking model as person_step."""

    def __init__(self, p0, sigma_meas=0.2, sigma_v=PERSON_SIGMA_V, tau=PERSON_TAU):
        I, Z = np.eye(2), np.zeros((2, 2))
        a = np.exp(-DT / tau)
        self.F = np.block([[I, DT * I], [Z, a * I]])
        self.H = np.hstack([I, Z])
        self.Q = np.diag([1e-4] * 2 + [sigma_v**2 * (1 - a**2)] * 2)
        self.R = sigma_meas**2 * I
        self.s = np.concatenate([p0, np.zeros(2)])
        self.P = np.diag([sigma_meas**2] * 2 + [sigma_v**2] * 2)

    @property
    def p_hat(self):
        return self.s[:2]

    def predict(self):
        self.s = self.F @ self.s
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, y):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (y - self.H @ self.s)
        self.P = (np.eye(4) - K @ self.H) @ self.P


# ----------------------------------------------------------------------------- sensor model
class SensorModel:
    """p(z | g, d, L) from the measured confusion matrices, interpolated between grid points."""

    def __init__(self, path=SENSOR_MODEL, prior_count=1.0):
        data = np.load(path)
        self.d_grid = data["d_grid"].astype(float)
        self.blur_grid = data["blur_grid"].astype(float)
        self.classes = [str(c) for c in data["classes"]]
        counts = data["conf"] + prior_count               # Laplace smoothing: no reading is impossible
        self.table = counts / counts.sum(axis=-1, keepdims=True)   # each row g sums to 1 over z

    def likelihood(self, d, blur):
        """5x5 matrix L[g, z] = p(z | g) at range d [m] and blur [px] (clamped to the measured grid)."""
        i, td = _bracket(self.d_grid, d)
        j, tb = _bracket(self.blur_grid, blur)
        T = self.table
        return ((1 - td) * (1 - tb) * T[i, j] + td * (1 - tb) * T[i + 1, j]
                + (1 - td) * tb * T[i, j + 1] + td * tb * T[i + 1, j + 1])

    def measure(self, g, d, blur, rng):
        """Simulate one CNN reading of true gesture g."""
        return rng.choice(len(self.classes), p=self.likelihood(d, blur)[g])


def _bracket(grid, x):
    """Index i and weight t so that x = (1 - t) grid[i] + t grid[i + 1], with x clamped to the grid."""
    x = np.clip(x, grid[0], grid[-1])
    i = int(np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2))
    return i, (x - grid[i]) / (grid[i + 1] - grid[i])


# ----------------------------------------------------------------------------- belief
def belief_update(b, z, lik):
    """Bayes rule: b'(g) is proportional to p(z | g) b(g)."""
    b = b * lik[:, z]
    return b / b.sum()


def entropy(b):
    """Shannon entropy of the gesture belief [bits]; log2(5) = 2.32 bits means 'no idea'."""
    b = b[b > 0]
    return float(-(b * np.log2(b)).sum())
