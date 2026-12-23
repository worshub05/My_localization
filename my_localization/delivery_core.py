"""Parcel pick-and-place: layout, inverse kinematics and vision. No ROS.

The parcel carries a small ArUco tag. The arm camera measures the tag, so
the grasp point is found relative to the robot and does not depend on the
localization error.
"""
import math

import cv2
import numpy as np

from my_localization import fiducials as fid
from my_localization import manipulator as mp
from my_localization import warehouse as wh

TABLE_TOP = 0.65                 # m
TABLE_SIDE = 0.24
PARCEL = (0.05, 0.05, 0.10)      # x, y, z size
PARCEL_Z = TABLE_TOP + PARCEL[2] / 2
PICK_XY = (2.86, -0.62)          # beside the stop at (3, 0)
PLACE_XY = (11.86, 5.62)         # beside the packing station
TAG_ID = 49                      # warehouse markers use 0..45
TAG_PLATE = 0.05
TAG_SIZE = TAG_PLATE * fid.TAG_CELLS / fid.PLATE_CELLS
TAG_DZ = 0.02                    # tag centre above the parcel centre
TOOL_X = 0.095                   # grasp point along the end effector
OPEN, CLOSED = 0.0, 0.015        # finger joint positions


def route():
    """Waypoints DOCK -> PICK -> PLACE -> DOCK as (x, y, tag)."""
    wps = [(*wh.NODES['DOCK'], None)]
    here = 'DOCK'
    for node, tag in (('a0_3', 'PICK'), ('PACK', 'PLACE'), ('DOCK', None)):
        path = wh.shortest_path(here, node)[1:]
        for i, n in enumerate(path):
            wps.append((*wh.NODES[n], tag if i == len(path) - 1 else None))
        here = node
    return wh._drop_collinear(wps)


def base_point(pose, xy, z):
    """A world point seen from base_link at pose (x, y, yaw)."""
    x, y, th = pose
    dx, dy = xy[0] - x, xy[1] - y
    c, s = math.cos(th), math.sin(th)
    return np.array([c * dx + s * dy, -s * dx + c * dy, z - mp.BASE_Z])


def grasp_joints(point, tool=TOOL_X):
    """Joints that put the grasp point at `point` (base_link), gripper level.

    Returns None if the point is out of reach.
    """
    cx, _, cz = mp.CARRIAGE_XYZ
    dx, dy = point[0] - cx, point[1]
    r = math.hypot(dx, dy) - tool - mp.WRIST
    cos_e = ((r * r - mp.UPPER_ARM ** 2 - mp.FOREARM ** 2)
             / (2 * mp.UPPER_ARM * mp.FOREARM))
    if r <= 0.0 or abs(cos_e) > 1.0:
        return None
    elbow = math.acos(cos_e)
    shoulder = -math.atan2(mp.FOREARM * math.sin(elbow),
                           mp.UPPER_ARM + mp.FOREARM * cos_e)
    q = {'lift_joint': float(point[2]) - cz - mp.SHOULDER_Z,
         'arm_yaw_joint': math.atan2(dy, dx), 'shoulder_joint': shoulder,
         'elbow_joint': elbow, 'wrist_joint': -(shoulder + elbow)}
    for k, v in q.items():
        if not mp.LIMITS[k][0] <= v <= mp.LIMITS[k][1]:
            return None
    return q


def locate_parcel(rgb, q, detector, hfov=1.05):
    """Parcel centre in base_link from an arm-camera image, or None."""
    corners = dict(fid.detect_tags(rgb, detector)).get(TAG_ID)
    if corners is None:
        return None
    K = fid.camera_matrix(rgb.shape[1], rgb.shape[0], hfov)
    h = TAG_SIZE / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    ok, _, tvec = cv2.solvePnP(obj, corners, K, None,
                               flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    right, down, ahead = tvec.ravel()
    tag = mp.camera_pose_in_base(q) @ [ahead, -right, -down, 1.0]
    # step from the tag face to the parcel centre, away from the arm
    d = tag[:2] - mp.CARRIAGE_XYZ[:2]
    d = d / np.linalg.norm(d)
    return np.array([tag[0] + d[0] * PARCEL[1] / 2,
                     tag[1] + d[1] * PARCEL[1] / 2, tag[2] - TAG_DZ])
