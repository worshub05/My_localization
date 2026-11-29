"""Unit tests for the ROS-independent warehouse modules.

Run from the package folder (no ROS needed):
    python3 -m pytest test/test_warehouse_core.py -v
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from my_localization import warehouse as wh  # noqa: E402
from my_localization.controller import PathFollower  # noqa: E402
from my_localization.motion import (  # noqa: E402
    NoisyOdometry, odom_increment, wrap)
from my_localization.pf_core import ParticleFilter  # noqa: E402

DEFAULT_ORDERS = ['R0-S2', 'R1-S3', 'R2-S1', 'R2-N4']


# ---- layout and planning -------------------------------------------------
def test_layout_counts():
    assert len(wh.RACKS) == 3
    assert len(wh.MARKERS) == len(wh.MARKER_NORMALS) == 46
    assert len(wh.PICK_SLOTS) == 24


def test_markers_sit_in_free_space():
    for x, y in wh.MARKERS:
        assert not wh.in_collision(x, y, radius=0.0)


@pytest.mark.parametrize('slot', sorted(wh.PICK_SLOTS))
def test_every_slot_reachable_without_hitting_racks(slot):
    path = wh.shortest_path('DOCK', slot)
    assert path[0] == 'DOCK' and path[-1] == wh.PICK_SLOTS[slot]
    for a, b in zip(path, path[1:]):
        (x0, y0), (x1, y1) = wh.NODES[a], wh.NODES[b]
        for t in np.linspace(0, 1, 25):
            assert not wh.in_collision(x0 + t * (x1 - x0), y0 + t * (y1 - y0))


def test_mission_route_shape():
    order, wps = wh.plan_mission(DEFAULT_ORDERS)
    assert sorted(order) == sorted(DEFAULT_ORDERS)
    stops = [w[2] for w in wps if w[2]]
    assert stops == order + ['PACK', 'DOCK']
    assert wps[0][:2] == wh.DOCK and wps[-1][:2] == wh.DOCK


def test_optimised_order_is_never_longer():
    def route_len(wps):
        return sum(math.dist(a[:2], b[:2]) for a, b in zip(wps, wps[1:]))
    picks = ['R2-N4', 'R0-S1', 'R1-N3', 'R0-N2', 'R2-S1']
    _, best = wh.plan_mission(picks, optimize=True)
    _, given = wh.plan_mission(picks, optimize=False)
    assert route_len(best) <= route_len(given) + 1e-9


def test_unknown_slot_rejected():
    with pytest.raises(KeyError):
        wh.plan_mission(['R9-X9'])


# ---- sensor model --------------------------------------------------------
def test_marker_behind_rack_is_hidden():
    # In aisle 0 facing +y: rack 0's north-face markers are behind rack 0
    seen = {i for i, _, _ in wh.visible_markers((5.0, 0.0, math.pi / 2))}
    north_face = {i for i, (x, y) in enumerate(wh.MARKERS)
                  if abs(y - (wh.RACKS[0][3] + wh.MARKER_OFFSET)) < 1e-9}
    assert north_face and not (seen & north_face)


def test_marker_must_face_camera_and_be_in_fov():
    pose = (5.0, 0.0, math.pi / 2)            # facing rack 0's south face
    seen = {i: (r, b) for i, r, b in wh.visible_markers(pose)}
    i = next(i for i, (x, y) in enumerate(wh.MARKERS)
             if x == 5.0 and abs(y - (0.75 - wh.MARKER_OFFSET)) < 1e-9)
    assert i in seen
    r, b = seen[i]
    assert r == pytest.approx(0.75 - wh.MARKER_OFFSET)
    assert b == pytest.approx(0.0, abs=1e-9)
    # Turned around, the same marker is behind the camera
    back = {j for j, _, _ in wh.visible_markers((5.0, 0.0, -math.pi / 2))}
    assert i not in back


def test_some_marker_visible_along_route():
    _, wps = wh.plan_mission(DEFAULT_ORDERS)
    for a, b in zip(wps, wps[1:]):
        if a[:2] == b[:2]:
            continue
        th = math.atan2(b[1] - a[1], b[0] - a[0])
        for t in np.linspace(0, 1, 15):
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), th)
            assert len(wh.visible_markers(p)) >= 1


# ---- motion and filtering -----------------------------------------------
def test_odom_increment_round_trip():
    prev, cur = (1.0, 2.0, 0.3), (1.5, 2.4, 0.9)
    r1, t, r2 = odom_increment(prev, cur)
    x = prev[0] + t * math.cos(prev[2] + r1)
    y = prev[1] + t * math.sin(prev[2] + r1)
    assert (x, y) == pytest.approx(cur[:2])
    assert wrap(prev[2] + r1 + r2) == pytest.approx(cur[2])


def test_noisy_odometry_drifts_but_not_when_still():
    odo = NoisyOdometry(seed=0)
    odo.step((0.0, 0.0, 0.0))
    for _ in range(5):
        assert odo.step((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
    for k in range(1, 301):                     # 10 m straight
        pose = odo.step((k / 30.0, 0.0, 0.0))
    assert pose[0] == pytest.approx(10.0 * 1.02, abs=0.5)   # +2 % bias


def test_particle_filter_tracks_with_markers():
    rng = np.random.default_rng(0)
    pf = ParticleFilter(wh.MARKERS, init_pose=(1.0, 0.0, 0.0), seed=0)
    odo = NoisyOdometry(seed=3)
    true = (1.0, 0.0, 0.0)
    prev = odo.step(true)
    for k in range(1, 300):                     # drive along aisle 0
        true = (1.0 + k * 0.4 / 30, 0.0, 0.0)
        dr = odo.step(true)
        pf.predict(*odom_increment(prev, dr))
        prev = dr
        if k % 6 == 0:
            pf.update([(i, r + rng.normal(0, 0.1), b + rng.normal(0, 0.05))
                       for i, r, b in wh.visible_markers(true)])
    x, y, _, _ = pf.estimate()
    assert math.hypot(x - true[0], y - true[1]) < 0.15


# ---- control and full mission -------------------------------------------
def test_path_follower_reaches_every_stop_with_perfect_pose():
    _, wps = wh.plan_mission(DEFAULT_ORDERS)
    f = PathFollower(wps)
    pose, t, dt, arrived = [0.0, 0.0, 0.0], 0.0, 0.05, []
    while not f.done and t < 400:
        v, w, events = f.command(tuple(pose), t)
        arrived += [tag for kind, tag in events if kind == 'arrived']
        pose[0] += v * dt * math.cos(pose[2])
        pose[1] += v * dt * math.sin(pose[2])
        pose[2] = wrap(pose[2] + w * dt)
        assert not wh.in_collision(pose[0], pose[1])
        t += dt
    assert f.done
    assert arrived == [w[2] for w in wps if w[2]]


def test_offline_mission_pf_succeeds_and_odometry_alone_drifts():
    from offline_sim import run_mission
    pf_run = run_mission(pose_source='pf', seed=1)
    assert pf_run['status'] == 'complete'
    errs = [math.dist(p[2:4], p[4:6]) for p in pf_run['picks']]
    assert max(errs) < 0.15
    odo_run = run_mission(pose_source='odom', seed=1)
    odo_errs = [math.dist(p[2:4], p[4:6]) for p in odo_run['picks']]
    assert odo_run['status'] != 'complete' or max(odo_errs) > 0.3
