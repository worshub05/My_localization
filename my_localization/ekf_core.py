"""Extended Kalman filter for the robot pose, independent of ROS.

State: x, y, heading theta and the gyro bias b (rad/s).

Inputs, each with its own step:
  * odometry gives the distance driven (``predict_translation``),
  * the gyro gives the turn rate (``predict_gyro``); its bias is part of
    the state, so the filter learns it from the landmark observations,
  * ``predict_heading`` takes a heading increment from odometry instead
    (the variant without an IMU),
  * when the robot has stood still for a second, the gyro reading is
    its bias (``predict_gyro(..., still=True)``); the bias is learned
    only this way, so a marker error cannot leak into it,
  * a landmark observation (id, range, bearing) corrects everything
    through ``update``. Landmark ids are known (fiducial tags), so there
    is no data association; a chi-square gate rejects bad detections.

Textbook EKF: Thrun et al., Probabilistic Robotics, ch. 3 and 7.
"""
import math

import numpy as np

from my_localization.pf_core import wrap


class EKF:
    """Pose EKF with gyro bias. ``landmarks`` is an (M, 2) array."""

    def __init__(self, landmarks, init_pose=(0.0, 0.0, 0.0),
                 init_std=(0.1, 0.05, 0.01), trans_std=0.08,
                 gyro_std=0.005, bias_walk=2e-5, range_std=0.12,
                 bearing_std=0.06, gate=13.8, estimate_bias=True,
                 max_rejects=12):
        self.landmarks = np.asarray(landmarks, dtype=float)
        self.x = np.array([init_pose[0], init_pose[1], init_pose[2], 0.0])
        self.P = np.diag([init_std[0] ** 2, init_std[0] ** 2,
                          init_std[1] ** 2, init_std[2] ** 2])
        self.trans_std = trans_std        # fraction of the distance driven
        self.gyro_std = gyro_std          # rad/s, white noise per sample
        self.bias_walk = bias_walk        # rad/s per sqrt(s)
        self.R = np.diag([range_std ** 2, bearing_std ** 2])
        self.gate = gate                  # chi-square limit, 2 dof
        self.estimate_bias = estimate_bias
        self.max_rejects = max_rejects    # in a row, then re-open the gate
        self.streak = 0
        self.recoveries = 0
        self.still_t = 0.0
        self.rejected = 0
        self.accepted = 0

    # --- prediction --------------------------------------------------
    def predict_translation(self, d):
        """Drive a signed distance d along the current heading."""
        x, y, th, _ = self.x
        c, s = math.cos(th), math.sin(th)
        self.x[0] = x + d * c
        self.x[1] = y + d * s
        F = np.eye(4)
        F[0, 2] = -d * s
        F[1, 2] = d * c
        sd = self.trans_std * abs(d)
        G = np.array([c, s, 0.0, 0.0])
        self.P = F @ self.P @ F.T + sd ** 2 * np.outer(G, G)

    def predict_gyro(self, omega, dt, still=False):
        """Turn by the measured rate minus the estimated bias.

        ``still`` says the wheels are not moving; after a second of that
        the gyro reading is used to learn the bias.
        """
        if dt <= 0.0:
            return
        self.still_t = self.still_t + dt if still else 0.0
        self.x[2] = wrap(self.x[2] + (omega - self.x[3]) * dt)
        F = np.eye(4)
        F[2, 3] = -dt
        Q = np.zeros((4, 4))
        Q[2, 2] = (self.gyro_std * dt) ** 2
        if self.estimate_bias:
            Q[3, 3] = self.bias_walk ** 2 * dt
        self.P = F @ self.P @ F.T + Q
        if self.still_t > 1.0:
            self.update_still(omega)

    def predict_heading(self, dtheta, sigma):
        """Turn by an increment (odometry) with std ``sigma``."""
        self.x[2] = wrap(self.x[2] + dtheta)
        self.P[2, 2] += sigma ** 2

    def update_still(self, omega):
        """Robot not moving: the gyro then reads just its bias."""
        if not self.estimate_bias or abs(omega - self.x[3]) > 0.03:
            return                  # reading too far off: robot is moving
        s = self.P[3, 3] + self.gyro_std ** 2
        k = self.P[:, 3] / s
        self.x = self.x + k * (omega - self.x[3])
        self.x[2] = wrap(self.x[2])
        self.P = self.P - np.outer(k, self.P[3, :])
        self.P = 0.5 * (self.P + self.P.T)
        self.x[3] = min(max(self.x[3], -0.03), 0.03)

    # --- correction --------------------------------------------------
    def update(self, obs, speed=0.0, turn=0.0, latency=0.0):
        """Fuse landmark observations [(id, range, bearing), ...].

        Detections arrive ``latency`` seconds late, so while the robot
        moves (``speed`` m/s, ``turn`` rad/s) they are less certain.
        """
        R = self.R + np.diag([(speed * latency) ** 2,
                              (turn * latency) ** 2])
        for lid, r, b in obs:
            lx, ly = self.landmarks[int(lid)]
            dx, dy = lx - self.x[0], ly - self.x[1]
            q = dx * dx + dy * dy
            rho = math.sqrt(q)
            if rho < 1e-6:
                continue
            z_hat = np.array([rho, wrap(math.atan2(dy, dx) - self.x[2])])
            H = np.array([[-dx / rho, -dy / rho, 0.0, 0.0],
                          [dy / q, -dx / q, -1.0, 0.0]])
            nu = np.array([r - z_hat[0], wrap(b - z_hat[1])])
            S = H @ self.P @ H.T + R
            if nu @ np.linalg.solve(S, nu) > self.gate:
                self.rejected += 1
                self.streak += 1
                if self.streak >= self.max_rejects:     # lost
                    self.streak = 0
                    self.recoveries += 1
                    if not self._relocalise(obs):
                        self.P[:3, :3] += np.diag([0.09, 0.09, 0.02])
                    break
                continue
            self.streak = 0
            K = self.P @ H.T @ np.linalg.inv(S)
            K[3, :] = 0.0           # the bias is learned only when still
            self.x = self.x + K @ nu
            self.x[2] = wrap(self.x[2])
            IKH = np.eye(4) - K @ H
            self.P = IKH @ self.P @ IKH.T + K @ R @ K.T   # Joseph form
            self.P = 0.5 * (self.P + self.P.T)
            self.accepted += 1

    def _relocalise(self, obs):
        """Rebuild the pose from two or more detections of this frame.

        Each detection puts the robot at landmark - range * direction. With
        two landmarks the heading follows in closed form; the result is
        used only if all detections agree with each other.
        """
        obs = list({int(o[0]): o for o in obs}.values())    # distinct tags
        if len(obs) < 2:
            return False
        L = [self.landmarks[int(o[0])] for o in obs]
        z = [o[1] * np.exp(1j * o[2]) for o in obs]
        rot = [complex(L[i][0] - L[j][0], L[i][1] - L[j][1]) /
               (z[i] - z[j]) for i in range(len(obs))
               for j in range(i + 1, len(obs)) if abs(z[i] - z[j]) > 0.3]
        if not rot:
            return False
        u = np.array(rot) / np.abs(rot)
        th = float(np.angle(u.mean()))
        if np.abs(np.angle(u / np.exp(1j * th))).max() > 0.15:
            return False
        pos = np.array([[L[i][0] - (z[i] * np.exp(1j * th)).real,
                         L[i][1] - (z[i] * np.exp(1j * th)).imag]
                        for i in range(len(obs))])
        if np.abs(pos - pos.mean(0)).max() > 0.25:
            return False
        self.x[:3] = [pos[:, 0].mean(), pos[:, 1].mean(), th]
        self.P[:3, :3] = np.diag([0.04, 0.04, 0.01])
        self.P[:3, 3] = self.P[3, :3] = 0.0
        return True

    def estimate(self):
        """Pose (x, y, theta), the bias and the pose covariance."""
        return (float(self.x[0]), float(self.x[1]), float(self.x[2]),
                float(self.x[3]), self.P[:3, :3].copy())
