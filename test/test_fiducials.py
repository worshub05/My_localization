import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import camsim  # noqa: E402
from my_localization import fiducials as fid  # noqa: E402
from my_localization import manipulator as mp  # noqa: E402
from my_localization import warehouse as wh  # noqa: E402

DET = fid.make_detector()


def truth(pose):
    """Reference (id, range, bearing) from the base pose for every marker."""
    return {i: (r, b) for i, r, b in wh.visible_markers(pose)}


def observe(pose, **kw):
    img = camsim.render_front(pose, **kw)
    return fid.observations(img, DET, camsim.K, mp.FRONT_CAMERA_XYZ,
                            mp.FRONT_CAMERA_PITCH, n_tags=len(wh.MARKERS))


def test_texture_is_detectable_for_every_id():
    for i in range(len(wh.MARKERS)):
        t = fid.tag_texture(i)
        found = fid.detect_tags(np.dstack([t] * 3), DET)
        assert [f[0] for f in found] == [i]


def test_detections_match_truth_in_an_aisle():
    pose = (1.0, 2.5, 0.0)                   # at the aisle mouth, facing east
    obs = observe(pose)
    assert len(obs) >= 1
    ref = truth(pose)
    for i, r, b in obs:
        assert i in ref
        assert abs(r - ref[i][0]) < 0.25
        assert abs(b - ref[i][1]) < 0.06


def test_mirrored_textures_are_still_read():
    pose = (1.0, 2.5, 0.0)
    normal = {i for i, _, _ in observe(pose)}
    mirrored = {i for i, _, _ in observe(pose, mirror_x_faces=True)}
    assert normal and normal == mirrored


def test_no_false_ids_on_a_blank_wall():
    rng = np.random.default_rng(1)
    pose = (6.0, 2.5, math.pi / 2)           # facing a rack side
    for i, _, _ in observe(pose, rng=rng):
        assert i in truth(pose)
