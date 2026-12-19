"""Tests for the EKF (no ROS needed).

Run from the package folder:
    python3 -m pytest test/test_ekf.py -v
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from my_localization.ekf_core import EKF  # noqa: E402

LANDMARKS = np.array([[0.0, 5.0], [6.0, 5.0], [6.0, -5.0], [0.0, -5.0]])


def true_obs(pose, ids=range(4)):
    x, y, th = pose
    out = []
    for i in ids:
        dx, dy = LANDMARKS[i] - (x, y)
        b = math.atan2(dy, dx) - th
        out.append((i, math.hypot(dx, dy), math.atan2(math.sin(b),
                                                      math.cos(b))))
    return out


def test_perfect_measurements_pull_in_a_wrong_start():
    f = EKF(LANDMARKS, init_pose=(0.3, -0.2, 0.1))
    for _ in range(20):
        f.update(true_obs((0.0, 0.0, 0.0)))
    x, y, th, _, _ = f.estimate()
    assert math.hypot(x, y) < 0.03
    assert abs(th) < 0.02


def test_translation_moves_along_heading():
    f = EKF(LANDMARKS, init_pose=(1.0, 2.0, math.pi / 2))
    f.predict_translation(0.5)
    x, y, _, _, _ = f.estimate()
    assert abs(x - 1.0) < 1e-9 and abs(y - 2.5) < 1e-9
    f.predict_translation(-0.5)                  # backwards
    assert abs(f.estimate()[1] - 2.0) < 1e-9


def test_covariance_grows_when_driving_and_shrinks_on_update():
    f = EKF(LANDMARKS)
    p0 = np.trace(f.P[:2, :2])
    for _ in range(100):
        f.predict_translation(0.05)
    p1 = np.trace(f.P[:2, :2])
    assert p1 > p0
    f.update(true_obs((5.0, 0.0, 0.0)))
    assert np.trace(f.P[:2, :2]) < p1
    assert np.allclose(f.P, f.P.T)
    assert np.all(np.linalg.eigvalsh(f.P) > 0)


def test_gate_rejects_a_wild_detection():
    f = EKF(LANDMARKS)
    before = f.x.copy()
    r, b = true_obs((0.0, 0.0, 0.0))[0][1:]
    f.update([(0, r + 4.0, b)])
    assert f.rejected == 1 and f.accepted == 0
    assert np.allclose(f.x, before)


def test_standing_still_reveals_the_gyro_bias():
    f = EKF(LANDMARKS)
    for _ in range(300):                       # 3 s at 100 Hz
        f.predict_gyro(0.004, 0.01, still=True)
    assert abs(f.estimate()[3] - 0.004) < 0.0008
    assert abs(f.estimate()[2]) < 0.01         # heading stayed put


def test_gyro_turning_is_not_mistaken_for_bias():
    f = EKF(LANDMARKS)
    for _ in range(300):                       # turning at 0.2 rad/s
        f.predict_gyro(0.2, 0.01, still=True)
    assert abs(f.estimate()[3]) < 1e-9


def test_markers_do_not_change_the_bias():
    f = EKF(LANDMARKS, init_pose=(0.0, 0.3, 0.2))
    f.update(true_obs((0.0, 0.0, 0.0)))
    assert f.estimate()[3] == 0.0


def test_filter_recovers_after_a_lost_streak():
    f = EKF(LANDMARKS)
    f.x[:3] = [1.5, -1.0, 0.6]                 # far from the truth
    f.P[:3, :3] = np.diag([0.01, 0.01, 0.0025])  # and sure of itself
    for _ in range(40):
        f.update(true_obs((0.0, 0.0, 0.0)))
    assert f.recoveries >= 1
    x, y, th, _, _ = f.estimate()
    assert math.hypot(x, y) < 0.05 and abs(th) < 0.03


def test_latency_widens_the_measurement_noise_while_moving():
    slow, fast = EKF(LANDMARKS), EKF(LANDMARKS)
    obs = [(0, 5.0 + 0.3, math.pi / 2)]
    slow.update(obs, 0.0, 0.0, 0.15)
    fast.update(obs, 0.0, 1.0, 0.15)
    assert abs(fast.x[2]) < abs(slow.x[2]) + 1e-12


def test_gyro_without_bias_estimation_drifts():
    f = EKF(LANDMARKS, estimate_bias=False)
    for _ in range(1000):
        f.predict_gyro(0.004, 0.01)            # 10 s
    assert abs(f.estimate()[2] - 0.04) < 1e-6


def test_offline_mission_on_ekf_succeeds_and_learns_the_bias():
    from offline_sim import run_mission
    run = run_mission(pose_source='ekf', seed=1)
    assert run['status'] == 'complete'
    errs = [math.dist(p[2:4], p[4:6]) for p in run['picks']]
    assert max(errs) < 0.15
    est_bias = run['est'][-1][3]
    # the bias (about 3 mrad/s) is only weakly observable: expect the
    # right sign and an error well below the bias itself
    assert est_bias * run['gyro_bias'] > 0
    assert abs(est_bias - run['gyro_bias']) < 0.002


def test_ekf_with_gyro_beats_odometry_heading_in_marker_outages():
    from offline_sim import run_mission
    run = run_mission(pose_source='truth', seed=3,
                      blackouts=((60.0, 90.0), (150.0, 180.0)))
    traj = np.array(run['traj'], dtype=float)
    est = np.array(run['est'], dtype=float)
    gt = traj[:, 1:3]
    with_gyro = np.hypot(*(est[:, 0:2] - gt).T)
    odom_only = np.hypot(*(est[:, 4:6] - gt).T)
    assert with_gyro.max() < 0.25
    assert with_gyro.mean() < odom_only.mean()
