"""ArUco fiducial tags: texture generation and pose from a camera image.

Pure functions (no ROS), so they can be unit-tested. A tag is a 4x4 ArUco
marker with a white quiet zone, printed on a square plate. The detector
returns, for every tag it can read, the tag's range and bearing measured
from the robot's base_link, which is what the particle filter expects.
"""
import math

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
CELL_PX = 32                    # texture pixels per marker cell
TAG_CELLS = 6                   # 4x4 data + 1 cell black border each side
MARGIN_CELLS = 1                # white quiet zone around the tag
PLATE_CELLS = TAG_CELLS + 2 * MARGIN_CELLS
PLATE_SIZE = 0.60               # metres, side of the plate
TAG_LENGTH = PLATE_SIZE * TAG_CELLS / PLATE_CELLS   # black square, 0.45 m


def tag_texture(tag_id):
    """Plate texture (white margin + marker) as a uint8 grey image."""
    d = cv2.aruco.getPredefinedDictionary(DICT)
    size = TAG_CELLS * CELL_PX
    if hasattr(cv2.aruco, 'generateImageMarker'):          # OpenCV >= 4.7
        tag = cv2.aruco.generateImageMarker(d, int(tag_id), size)
    else:                                                  # OpenCV 4.6
        tag = cv2.aruco.drawMarker(d, int(tag_id), size)
    m = MARGIN_CELLS * CELL_PX
    return cv2.copyMakeBorder(tag, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def camera_matrix(width, height, hfov):
    f = (width / 2.0) / math.tan(hfov / 2.0)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


class _LegacyDetector:
    """Same detectMarkers() interface on OpenCV 4.6 (no ArucoDetector)."""

    def __init__(self, dictionary, params):
        self.dictionary, self.params = dictionary, params

    def detectMarkers(self, gray):
        return cv2.aruco.detectMarkers(gray, self.dictionary,
                                       parameters=self.params)


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(DICT)
    if hasattr(cv2.aruco, 'ArucoDetector'):                # OpenCV >= 4.7
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(d, params)
    params = cv2.aruco.DetectorParameters_create()         # OpenCV 4.6
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return _LegacyDetector(d, params)


def _tag_corners_3d(length):
    h = length / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]],
                    dtype=np.float64)


def detect_tags(rgb, detector):
    """Corners of every readable tag: [(id, corners 4x2 float64)].

    The image is searched as it is and mirrored, because a texture on a
    box face can come out mirrored depending on which face it is on.
    Corners are returned clockwise in the original image.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    w = gray.shape[1]
    found = {}
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            found[int(i)] = c.reshape(4, 2).astype(np.float64)
    corners, ids, _ = detector.detectMarkers(cv2.flip(gray, 1))
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in found:
                continue
            c = c.reshape(4, 2).astype(np.float64)
            c[:, 0] = (w - 1) - c[:, 0]          # un-mirror ...
            found[int(i)] = c[[0, 3, 2, 1]]      # ... and restore clockwise
    return sorted(found.items())


def camera_axes_in_base(pitch_up):
    """Columns = camera x (right), y (down), z (forward) in base_link axes."""
    zc = np.array([math.cos(pitch_up), 0.0, math.sin(pitch_up)])
    xc = np.array([0.0, -1.0, 0.0])
    yc = np.cross(zc, xc)
    return np.stack([xc, yc, zc], axis=1)


def tag_range_bearing(corners, K, cam_xyz, pitch_up, length=TAG_LENGTH,
                      max_reproj_px=3.0, min_cos_incidence=0.26):
    """(range, bearing) of a tag from base_link, or None if unreliable.

    The tag centre is found with a planar PnP solution, moved into
    base_link axes and reduced to the horizontal plane. Bearing is positive
    to the left (counter-clockwise), like the particle filter expects.
    """
    ok, rvec, tvec = cv2.solvePnP(_tag_corners_3d(length), corners, K, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(_tag_corners_3d(length), rvec, tvec, K, None)
    err = float(np.abs(proj.reshape(4, 2) - corners).max())
    t = tvec.ravel()
    if err > max_reproj_px or t[2] <= 0.0:
        return None
    normal_cam = cv2.Rodrigues(rvec)[0][:, 2]
    if abs(float(normal_cam @ t)) / np.linalg.norm(t) < min_cos_incidence:
        return None                                   # too oblique to trust
    p = np.asarray(cam_xyz) + camera_axes_in_base(pitch_up) @ t
    return math.hypot(p[0], p[1]), math.atan2(p[1], p[0])


def observations(rgb, detector, K, cam_xyz, pitch_up, n_tags=None,
                 max_range=5.0):
    """[(id, range, bearing)] for every tag read in the image."""
    out = []
    for tag_id, corners in detect_tags(rgb, detector):
        if n_tags is not None and tag_id >= n_tags:
            continue
        rb = tag_range_bearing(corners, K, cam_xyz, pitch_up)
        if rb is None or rb[0] > max_range:
            continue
        out.append((tag_id, rb[0], rb[1]))
    return out
