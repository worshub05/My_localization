"""Particle filter (Monte Carlo localization), independent of ROS.

Algorithm (Thrun et al., Probabilistic Robotics, ch. 4 and 8):
  1. Initialise N particles around the known start pose.
  2. Predict: apply each odometry increment (rot1, trans, rot2) to every
     particle with sampled noise (odometry motion model).
  3. Update: weight each particle by the Gaussian likelihood of each
     measured landmark range and bearing.
  4. Resample (low-variance) when the effective sample size drops below
     N/2, then add a small jitter to keep particle diversity.
  5. Estimate: weighted mean of x, y and circular mean of heading.
"""
import math

import numpy as np


def wrap(angle):
    """Wrap angle(s) to [-pi, pi]; works on scalars and arrays."""
    return np.arctan2(np.sin(angle), np.cos(angle))


class ParticleFilter:
    """Landmark-based particle filter over the pose (x, y, theta).

    ``landmarks`` is an (M, 2) array; a landmark's id is its row index.
    """

    def __init__(self, landmarks, n=500, init_pose=(0.0, 0.0, 0.0),
                 init_std=(0.1, 0.05), alphas=(0.1, 0.05, 0.1, 0.05),
                 range_std=0.2, bearing_std=0.1, jitter=(0.01, 0.005),
                 seed=0):
        self.landmarks = np.asarray(landmarks, dtype=float)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.a1, self.a2, self.a3, self.a4 = alphas
        self.range_std = range_std
        self.bearing_std = bearing_std
        self.jitter = jitter                      # (xy std, theta std)
        self.p = np.empty((n, 3))                 # particles: x, y, theta
        self.p[:, 0] = self.rng.normal(init_pose[0], init_std[0], n)
        self.p[:, 1] = self.rng.normal(init_pose[1], init_std[0], n)
        self.p[:, 2] = wrap(self.rng.normal(init_pose[2], init_std[1], n))
        self.w = np.full(n, 1.0 / n)              # weights

    def predict(self, rot1, trans, rot2):
        """Sample from the odometry motion model for every particle."""
        n = self.n
        s_r1 = self.a1 * abs(rot1) + self.a2 * abs(trans)
        s_t = self.a3 * abs(trans) + self.a4 * (abs(rot1) + abs(rot2))
        s_r2 = self.a1 * abs(rot2) + self.a2 * abs(trans)
        r1 = rot1 + self.rng.normal(0.0, s_r1, n)
        t = trans + self.rng.normal(0.0, s_t, n)
        r2 = rot2 + self.rng.normal(0.0, s_r2, n)
        self.p[:, 0] += t * np.cos(self.p[:, 2] + r1)
        self.p[:, 1] += t * np.sin(self.p[:, 2] + r1)
        self.p[:, 2] = wrap(self.p[:, 2] + r1 + r2)

    def update(self, obs):
        """Weight particles by landmark likelihood. obs = [(id, r, b), ...]"""
        if not obs:
            return
        log_w = np.log(self.w + 1e-300)
        for lid, r, b in obs:
            lx, ly = self.landmarks[int(lid)]
            dx = lx - self.p[:, 0]
            dy = ly - self.p[:, 1]
            r_hat = np.hypot(dx, dy)
            b_hat = wrap(np.arctan2(dy, dx) - self.p[:, 2])
            log_w += -0.5 * ((r - r_hat) / self.range_std) ** 2
            log_w += -0.5 * (wrap(b - b_hat) / self.bearing_std) ** 2
        log_w -= log_w.max()                      # numerical stability
        self.w = np.exp(log_w)
        self.w /= self.w.sum()
        if self.n_eff() < self.n / 2.0:
            self.resample()

    def n_eff(self):
        """Effective sample size of the current weights."""
        return 1.0 / np.sum(self.w ** 2)

    def resample(self):
        """Low-variance (systematic) resampling + small jitter."""
        positions = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.searchsorted(np.cumsum(self.w), positions)
        idx = np.minimum(idx, self.n - 1)
        self.p = self.p[idx]
        self.p[:, 0:2] += self.rng.normal(0.0, self.jitter[0], (self.n, 2))
        self.p[:, 2] = wrap(
            self.p[:, 2] + self.rng.normal(0.0, self.jitter[1], self.n))
        self.w = np.full(self.n, 1.0 / self.n)

    def estimate(self):
        """Weighted mean pose and x-y covariance."""
        x = np.sum(self.w * self.p[:, 0])
        y = np.sum(self.w * self.p[:, 1])
        th = math.atan2(np.sum(self.w * np.sin(self.p[:, 2])),
                        np.sum(self.w * np.cos(self.p[:, 2])))
        cov = np.cov(self.p[:, 0:2].T, aweights=self.w)
        return x, y, th, cov
