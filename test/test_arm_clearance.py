"""The audit's arm moves keep clear of racks and walls (no ROS).

Joints do not move in step, so every mix of joint progress between two
poses is checked, with the robot up to 8 cm off the aisle centre.
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from my_localization import inventory as inv  # noqa: E402
from my_localization import manipulator as mp  # noqa: E402
from my_localization import warehouse as wh  # noqa: E402
from my_localization.audit_node import plan_tour  # noqa: E402

# (joint, link length, radius that encloses the link)
LINKS = (('shoulder_joint', mp.UPPER_ARM, 0.035),
         ('elbow_joint', mp.FOREARM, 0.035),
         ('wrist_joint', mp.WRIST, 0.042),
         (None, 0.115, 0.066))          # end effector and fingers


def arm_points(q):
    cx, cy, cz = mp.CARRIAGE_XYZ
    m = mp._t(cx, cy, cz + q['lift_joint'] + mp.SHOULDER_Z)
    m = m @ mp._rz(q['arm_yaw_joint'])
    for joint, length, radius in LINKS:
        if joint:
            m = m @ mp._ry(q[joint])
        for f in np.linspace(0.0, 1.0, 8):
            yield (m @ [length * f, 0, 0, 1])[:3], radius
        m = m @ mp._t(length, 0, 0)


def clearance(pose, q):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    x0, x1, y0, y1 = wh.WALLS
    best = math.inf
    for p, r in arm_points(q):
        wx, wy = x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]
        wz = mp.BASE_Z + p[2]
        if wz < wh.RACK_HEIGHT + r:
            for a, b, lo, hi in wh.RACKS:
                best = min(best, math.hypot(max(a - wx, 0, wx - b),
                                            max(lo - wy, 0, wy - hi)) - r)
        if wz < wh.WALL_HEIGHT + r:
            best = min(best, min(wx - x0, x1 - wx, wy - y0, y1 - wy) - r)
    return best


def sweep(pose, a, b, steps=5):
    moving = [k for k in a if abs(a[k] - b[k]) > 1e-3]
    best = math.inf
    for fr in itertools.product(np.linspace(0, 1, steps), repeat=len(moving)):
        q = dict(a)
        for k, f in zip(moving, fr):
            q[k] = a[k] + f * (b[k] - a[k])
        best = min(best, clearance(pose, q))
    return best


def test_every_arm_move_of_the_full_audit_stays_clear():
    stops = inv.group_by_stop(inv.all_slots())
    _, wps = plan_tour(stops)
    worst, moves = math.inf, 0
    for prev, w in zip(wps, wps[1:]):
        if w[2] not in stops:
            continue
        for off in (-0.08, 0.0, 0.08):
            heading = math.atan2(w[1] - prev[1], w[0] - prev[0])
            now = dict(mp.STOW)
            for slot in stops[w[2]]:
                for level in range(len(inv.LEVEL_Z)):
                    target, _ = inv.label_pose(slot, level)
                    pose = (w[0], w[1] + off, heading)
                    q = mp.aim_camera(pose, target)
                    if q is None:           # stow, turn to the rack, aim
                        worst = min(worst, sweep(pose, now, mp.STOW))
                        now = dict(mp.STOW)
                        heading = math.atan2(target[1] - pose[1],
                                             target[0] - pose[0])
                        pose = (pose[0], pose[1], heading)
                        q = mp.aim_camera(pose, target)
                    assert q is not None
                    worst = min(worst, sweep(pose, now, q))
                    now, moves = q, moves + 1
            end = (w[0], w[1] + off, heading)
            worst = min(worst, sweep(end, now, mp.STOW))
    assert moves > 100
    assert worst > 0.15
