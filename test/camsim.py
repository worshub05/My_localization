"""Tiny renderer of the front camera view of the ArUco tags (test helper)."""
import math

import cv2
import numpy as np

from my_localization import fiducials as fid
from my_localization import manipulator as mp
from my_localization import warehouse as wh

W, H = 424, 240
CAM_Z = mp.BASE_Z + mp.FRONT_CAMERA_XYZ[2]
K = fid.camera_matrix(W, H, mp.FRONT_CAMERA_HFOV)
_TEX = {}


def texture(i, mirror=False):
    if (i, mirror) not in _TEX:
        t = fid.tag_texture(i)
        t = np.dstack([t] * 3)
        _TEX[(i, mirror)] = np.ascontiguousarray(t[:, ::-1] if mirror else t)
    return _TEX[(i, mirror)]


def render_front(pose, rng=None, mirror_x_faces=False, brightness=170):
    """HxWx3 uint8 image seen by the front camera at base pose (x, y, yaw)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    cam = np.array([x + c * mp.FRONT_CAMERA_XYZ[0],
                    y + s * mp.FRONT_CAMERA_XYZ[0], CAM_Z])
    p = mp.FRONT_CAMERA_PITCH
    fwd = np.array([math.cos(p) * c, math.cos(p) * s, math.sin(p)])
    right = np.array([s, -c, 0.0])
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=1)           # camera -> world
    img = np.full((H, W, 3), brightness, np.uint8)
    if rng is not None:
        noise = rng.normal(0, 3, img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    items = []
    h = fid.PLATE_SIZE / 2.0
    for i, ((mx, my), (nx, ny)) in enumerate(zip(wh.MARKERS,
                                                 wh.MARKER_NORMALS)):
        d = math.hypot(mx - cam[0], my - cam[1])
        if d > 8.0 or d < 0.2:
            continue
        if (cam[0] - mx) * nx + (cam[1] - my) * ny <= 0:   # faces away
            continue
        if any(wh.segment_hits_box((cam[0], cam[1]), (mx, my), b)
               for b in wh.RACKS):
            continue
        rx, ry = -ny, nx
        zc = wh.MARKER_HEIGHT
        pts = np.array([[mx - rx * h, my - ry * h, zc + h],
                        [mx + rx * h, my + ry * h, zc + h],
                        [mx + rx * h, my + ry * h, zc - h],
                        [mx - rx * h, my - ry * h, zc - h]])
        pc = (pts - cam) @ R
        if (pc[:, 2] < 0.1).any():
            continue
        uv = np.stack([K[0, 2] + K[0, 0] * pc[:, 0] / pc[:, 2],
                       K[1, 2] + K[1, 1] * pc[:, 1] / pc[:, 2]], 1)
        if (uv[:, 0] < 0).any() or (uv[:, 0] > W - 1).any() \
                or (uv[:, 1] < 0).any() or (uv[:, 1] > H - 1).any():
            continue                                      # not fully in view
        mirrored = bool(nx) and mirror_x_faces
        items.append((d, i, uv.astype(np.float32), mirrored))
    n = fid.PLATE_CELLS * fid.CELL_PX - 1
    src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    for d, i, uv, mir in sorted(items, reverse=True):
        M = cv2.getPerspectiveTransform(src, uv)
        tex = texture(i, mir)
        warped = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_AREA
                                     if False else cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M,
                                   (W, H))
        img[mask > 127] = warped[mask > 127]
    return img
