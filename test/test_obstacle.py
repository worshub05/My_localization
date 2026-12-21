"""Obstacle stop tests on a ray-cast model of the warehouse (no ROS).

    python3 -m pytest test/test_obstacle.py -v
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from my_localization import inventory as inv  # noqa: E402
from my_localization import warehouse as wh  # noqa: E402
from my_localization.audit_node import plan_tour  # noqa: E402
from my_localization.controller import PathFollower  # noqa: E402
from my_localization.obstacle import (  # noqa: E402
    LIDAR_X, SpeedLimiter, gap_ahead)

ANGLES = np.linspace(-1.8, 1.8, 360)


def scan(pose, boxes):
    """Ranges against axis-aligned boxes and the outer walls (slab method)."""
    x, y, th = pose
    o = np.array([x + LIDAR_X * math.cos(th), y + LIDAR_X * math.sin(th)])
    d = np.stack([np.cos(th + ANGLES), np.sin(th + ANGLES)], 1) + 1e-12
    x0, x1, y0, y1 = wh.WALLS
    far = np.maximum(([x0, y0] - o) / d, ([x1, y1] - o) / d).min(1)
    for bx0, bx1, by0, by1 in boxes:
        a, b = ([bx0, by0] - o) / d, ([bx1, by1] - o) / d
        near, out = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
        hit = (near <= out) & (near > 0)
        far[hit] = np.minimum(far[hit], near[hit])
    return far


def drive(box=None, remove_at=None, offset=0.0, t_end=400.0):
    """Drive the quick tour; return (finished, speeds limited, min gap)."""
    stops = inv.group_by_stop(list(inv.QUICK_SLOTS))
    _, wps = plan_tour(stops)
    follower = PathFollower(wps, v_max=0.4, w_max=0.8, dwell=0.0)
    limiter = SpeedLimiter()
    pose, t, dt = [0.0, 0.0, 0.0], 0.0, 0.1
    limited, min_gap = 0, math.inf
    while t < t_end and not follower.done:
        boxes = list(wh.RACKS)
        if box and (remove_at is None or t < remove_at):
            boxes.append(box)
        gap = gap_ahead(scan(pose, boxes), -1.8, ANGLES[1] - ANGLES[0])
        seen = (pose[0], pose[1] + offset, pose[2])     # pose error
        v, w, _ = follower.command(seen, t)
        safe = limiter.limit(v, gap)
        limited += safe < v - 1e-9
        if v > 0:
            min_gap = min(min_gap, gap)
        pose[0] += safe * math.cos(pose[2]) * dt
        pose[1] += safe * math.sin(pose[2]) * dt
        pose[2] += w * dt
        t += dt
    return follower.done, limited, min_gap


def first_leg_box():
    """A 0.3 m box in the middle of the longest leg of the tour."""
    _, wps = plan_tour(inv.group_by_stop(list(inv.QUICK_SLOTS)))
    a, b = max(zip(wps, wps[1:]), key=lambda s: math.dist(s[0][:2], s[1][:2]))
    x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    return (x - 0.15, x + 0.15, y - 0.15, y + 0.15)


def test_empty_warehouse_never_slows_the_robot():
    for offset in (-0.1, 0.0, 0.1):
        done, limited, _ = drive(offset=offset)
        assert done and limited == 0


def test_box_stops_the_robot_before_contact():
    done, limited, min_gap = drive(box=first_leg_box(), t_end=200.0)
    assert not done and limited > 0
    assert 0.2 < min_gap <= 0.31


def test_robot_resumes_when_the_box_is_removed():
    done, limited, _ = drive(box=first_leg_box(), remove_at=150.0)
    assert done and limited > 0


def test_one_stray_beam_is_ignored():
    ranges = [math.inf] * 360
    ranges[180] = 0.3
    assert gap_ahead(ranges, -1.8, 3.6 / 359) == math.inf


def test_turning_and_reversing_are_not_limited():
    limiter = SpeedLimiter()
    assert limiter.limit(0.0, 0.1) == 0.0
    assert limiter.limit(-0.2, 0.1) == -0.2
    assert limiter.limit(0.4, 0.1) == 0.0
