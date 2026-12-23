"""Pick-and-place maths, vision and clearance (no ROS).

    python3 -m pytest test/test_delivery.py -v
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from my_localization import delivery_core as dc  # noqa: E402
from my_localization import fiducials as fid  # noqa: E402
from my_localization import manipulator as mp  # noqa: E402
from my_localization import warehouse as wh  # noqa: E402
from my_localization.controller import PathFollower  # noqa: E402
from my_localization.obstacle import SpeedLimiter, gap_ahead  # noqa: E402
from test_obstacle import ANGLES, scan  # noqa: E402

TABLES = [(x - dc.TABLE_SIDE / 2, x + dc.TABLE_SIDE / 2,
           y - dc.TABLE_SIDE / 2, y + dc.TABLE_SIDE / 2)
          for x, y in (dc.PICK_XY, dc.PLACE_XY)]


def test_route_visits_pick_then_place_and_returns():
    wps = dc.route()
    tags = [w[2] for w in wps if w[2]]
    assert tags == ['PICK', 'PLACE']
    assert wps[0][:2] == wps[-1][:2] == wh.NODES['DOCK']


def test_grasp_joints_put_the_tool_on_the_point():
    for xy in (dc.PICK_XY, (2.8, -0.58)):
        point = dc.base_point((3.0, 0.0, 0.0), xy, dc.PARCEL_Z)
        q = dc.grasp_joints(point)
        tool = mp.ee_pose_in_base(q) @ [dc.TOOL_X, 0, 0, 1]
        assert np.allclose(tool[:3], point, atol=1e-6)


def test_out_of_reach_point_is_refused():
    assert dc.grasp_joints(np.array([2.0, 0.0, 0.6])) is None


def render_tag(q, centre):
    """What the arm camera sees of the tag on a parcel at `centre` (base)."""
    W, H, hfov = 640, 480, 1.05
    K = fid.camera_matrix(W, H, hfov)
    cam = mp.camera_pose_in_base(q)
    d = centre[:2] - mp.CARRIAGE_XYZ[:2]
    d = np.append(d / np.linalg.norm(d), 0.0)
    face = centre - d * dc.PARCEL[1] / 2 + [0, 0, dc.TAG_DZ]
    right = np.cross(d, [0, 0, 1.0])
    h = dc.TAG_PLATE / 2
    pts = [face + right * a * h + np.array([0, 0, b * h])
           for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    pc = (np.array(pts) - cam[:3, 3]) @ cam[:3, :3]
    uv = np.stack([K[0, 2] - K[0, 0] * pc[:, 1] / pc[:, 0],
                   K[1, 2] - K[0, 0] * pc[:, 2] / pc[:, 0]], 1)
    tex = fid.tag_texture(dc.TAG_ID)
    n = tex.shape[0] - 1
    src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    M = cv2.getPerspectiveTransform(src, np.float32(uv))
    img = cv2.warpPerspective(tex, M, (W, H), borderValue=120)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def test_camera_locates_a_displaced_parcel_within_5_mm():
    face = (dc.PICK_XY[0], dc.PICK_XY[1] + dc.PARCEL[1] / 2,
            dc.PARCEL_Z + dc.TAG_DZ)
    q = mp.aim_camera((3.0, 0.0, 0.0), face, 0.22)
    detector = fid.make_detector()
    for dx, dy in ((0, 0), (0.05, 0.0), (-0.05, 0.03), (0.02, -0.03)):
        centre = dc.base_point((3.0 + dx, dy, 0.0), dc.PICK_XY, dc.PARCEL_Z)
        found = dc.locate_parcel(render_tag(q, centre), q, detector)
        assert found is not None
        assert np.linalg.norm(found - centre) < 0.005


def arm_to_tables(pose, q):
    """Smallest distance from the arm (to the wrist) to a table."""
    cx, cy, cz = mp.CARRIAGE_XYZ
    m = mp._t(cx, cy, cz + q['lift_joint'] + mp.SHOULDER_Z)
    m = m @ mp._rz(q['arm_yaw_joint'])
    best = math.inf
    x, y, th = pose
    for joint, length in (('shoulder_joint', mp.UPPER_ARM),
                          ('elbow_joint', mp.FOREARM),
                          ('wrist_joint', mp.WRIST + 0.115)):
        m = m @ mp._ry(q[joint])
        for f in np.linspace(0, 1, 10):
            p = (m @ [length * f, 0, 0, 1])[:3]
            wx = x + math.cos(th) * p[0] - math.sin(th) * p[1]
            wy = y + math.sin(th) * p[0] + math.cos(th) * p[1]
            above = mp.BASE_Z + p[2] - dc.TABLE_TOP
            for a, b, lo, hi in TABLES:
                out = math.hypot(max(a - wx, 0, wx - b),
                                 max(lo - wy, 0, wy - hi))
                best = min(best, math.hypot(out, max(above, 0)))
        m = m @ mp._t(length, 0, 0)
    return best


def test_arm_stays_above_the_tables_while_reaching():
    for pose, xy, z in (((3.0, 0.05, 0.0), dc.PICK_XY, dc.PARCEL_Z),
                        ((11.95, 5.0, 0.0), dc.PLACE_XY, dc.PARCEL_Z)):
        down = dc.grasp_joints(dc.base_point(pose, xy, z))
        above = dict(down, lift_joint=down['lift_joint'] + 0.12)
        folded = dict(mp.STOW, lift_joint=above['lift_joint'])
        for a, b in ((folded, above), (above, down)):
            for f in np.linspace(0, 1, 20):
                for g in np.linspace(0, 1, 20):
                    # lift and the other joints progress independently
                    q = {k: a[k] + (g if k == 'lift_joint' else f)
                         * (b[k] - a[k]) for k in a}
                    assert arm_to_tables(pose, q) > 0.02


def test_obstacle_stop_does_not_trip_on_the_tables():
    for offset in (-0.08, 0.0, 0.08):
        follower = PathFollower(dc.route(), v_max=0.4, w_max=0.8, dwell=0.0)
        limiter, pose, t = SpeedLimiter(), [0.0, 0.0, 0.0], 0.0
        while not follower.done and t < 300:
            gap = gap_ahead(scan(pose, list(wh.RACKS) + TABLES), -1.8,
                            ANGLES[1] - ANGLES[0])
            v, w, _ = follower.command((pose[0], pose[1] + offset, pose[2]), t)
            v = limiter.limit(v, gap)
            assert not limiter.blocked
            pose[0] += v * math.cos(pose[2]) * 0.1
            pose[1] += v * math.sin(pose[2]) * 0.1
            pose[2] += w * 0.1
            t += 0.1
        assert follower.done
