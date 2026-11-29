"""Motion helpers shared by the ROS nodes and the offline simulator.

Pure Python + NumPy (no ROS imports), so it can be unit-tested anywhere.

* ``odom_increment`` splits a pose change into (rot1, trans, rot2), the
  odometry motion model of Thrun et al., Probabilistic Robotics, ch. 5.4.
* ``NoisyOdometry`` turns near-perfect simulator odometry into realistic
  wheel odometry: a systematic calibration error (scale factors) plus
  zero-mean Gaussian noise that grows with the size of each motion.
"""
import math

import numpy as np


def wrap(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quat(q):
    """Yaw angle of a quaternion-like object with x, y, z, w fields."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_increment(prev, cur):
    """Decompose the motion prev -> cur into (rot1, trans, rot2).

    Poses are (x, y, theta). Backwards motion gives a negative trans.
    """
    px, py, pth = prev
    x, y, th = cur
    dx, dy = x - px, y - py
    trans = math.hypot(dx, dy)
    if trans < 1e-3:                     # turning on the spot
        rot1 = 0.0
    else:
        rot1 = wrap(math.atan2(dy, dx) - pth)
        if abs(rot1) > math.pi / 2:      # driving backwards
            rot1 = wrap(rot1 - math.pi)
            trans = -trans
    rot2 = wrap(th - pth - rot1)
    return rot1, trans, rot2


def is_still(rot1, trans, rot2, eps=1e-6):
    """True when an odometry increment is effectively zero."""
    return abs(trans) < eps and abs(rot1) < eps and abs(rot2) < eps


class NoisyOdometry:
    """Corrupt clean odometry with systematic and random error.

    Feed it the clean pose at every odometry tick with ``step``; it
    returns the integrated noisy (dead-reckoning) pose.
    """

    def __init__(self, alphas=(0.05, 0.02, 0.05, 0.01), trans_scale=1.02,
                 rot_scale=1.04, seed=42):
        self.a1, self.a2, self.a3, self.a4 = alphas
        self.trans_scale = trans_scale
        self.rot_scale = rot_scale
        self.rng = np.random.default_rng(seed)
        self.prev = None                 # previous clean pose
        self.pose = [0.0, 0.0, 0.0]      # noisy dead-reckoning pose

    def step(self, clean_pose):
        """Advance with a new clean pose and return the noisy pose."""
        if self.prev is None:
            self.prev = tuple(clean_pose)
            self.pose = list(clean_pose)
            return tuple(self.pose)

        rot1, trans, rot2 = odom_increment(self.prev, clean_pose)
        self.prev = tuple(clean_pose)
        if is_still(rot1, trans, rot2):
            return tuple(self.pose)

        at, ar1, ar2 = abs(trans), abs(rot1), abs(rot2)
        rot1_n = rot1 * self.rot_scale + self.rng.normal(
            0.0, self.a1 * ar1 + self.a2 * at)
        trans_n = trans * self.trans_scale + self.rng.normal(
            0.0, self.a3 * at + self.a4 * (ar1 + ar2))
        rot2_n = rot2 * self.rot_scale + self.rng.normal(
            0.0, self.a1 * ar2 + self.a2 * at)

        nx, ny, nth = self.pose
        nx += trans_n * math.cos(nth + rot1_n)
        ny += trans_n * math.sin(nth + rot1_n)
        nth = wrap(nth + rot1_n + rot2_n)
        self.pose = [nx, ny, nth]
        return tuple(self.pose)
