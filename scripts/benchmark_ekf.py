#!/usr/bin/env python3
"""Compare odometry, particle filter and EKF variants (no ROS needed).

Every estimator sees the same simulated mission: the robot drives the
warehouse route steered by the TRUE pose (so all estimators are judged
on identical data), with noisy odometry, a noisy gyro (fixed bias +
white noise) and the marker sensor. Two scenarios:

  normal   markers available as usual
  outage   markers unavailable for two 30 s stretches (tests how long
           each estimator stays accurate without landmark corrections)

Writes a Markdown table to results/offline/ekf_benchmark.md.

Usage:
    python3 scripts/benchmark_ekf.py --runs 10
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_sim import run_mission  # noqa: E402

OUTAGES = ((60.0, 90.0), (150.0, 180.0))
# (label, columns of x, y, theta in the log arrays)
ESTIMATORS = [
    ('Odometry only', 'traj', (4, 5, 6)),
    ('Gyro + odometry (no corrections)', 'est', (7, 8, 9)),
    ('Particle filter, 500 particles', 'traj', (7, 8, 9)),
    ('EKF, odometry + markers', 'est', (4, 5, 6)),
    ('EKF, odometry + gyro + markers', 'est', (0, 1, 2)),
]


def errors(res, kind, cols, lo=0.0):
    """Per-sample position and heading errors after time lo."""
    traj = np.array([r for r in res['traj']], dtype=float)
    src = traj if kind == 'traj' else np.array(res['est'], dtype=float)
    keep = traj[:, 0] >= lo
    gt = traj[keep, 1:4]
    est = src[keep][:, list(cols)]
    pos = np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])
    head = np.abs(np.arctan2(np.sin(est[:, 2] - gt[:, 2]),
                             np.cos(est[:, 2] - gt[:, 2])))
    return pos, head


def run_scenario(name, blackouts, runs):
    rows = {label: ([], [], []) for label, _, _ in ESTIMATORS}
    cpu_pf, cpu_ekf, bias_err = [], [], []
    for seed in range(1, runs + 1):
        res = run_mission(pose_source='truth', seed=seed,
                          blackouts=blackouts)
        cpu_pf.append(res['cpu_pf'])
        cpu_ekf.append(res['cpu_ekf'])
        bias_err.append(abs(res['est'][-1][3] - res['gyro_bias']))
        for label, kind, cols in ESTIMATORS:
            pos, head = errors(res, kind, cols)
            rows[label][0].append(math.sqrt(np.mean(pos ** 2)))
            rows[label][1].append(pos.max())
            rows[label][2].append(math.degrees(np.mean(head)))
    out = [f'**{name}** ({runs} missions, same data for every row)', '',
           '| Estimator | Position RMSE (m) | Worst error (m) | '
           'Mean heading error (deg) |', '| --- | --- | --- | --- |']
    for label, _, _ in ESTIMATORS:
        r, w, h = rows[label]
        out.append(f'| {label} | {np.mean(r):.3f} | {np.mean(w):.3f} | '
                   f'{np.mean(h):.2f} |')
    out.append('')
    return out, np.mean(cpu_pf), np.mean(cpu_ekf), np.mean(bias_err)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--out', default=os.path.join(
        'results', 'offline', 'ekf_benchmark.md'))
    args = ap.parse_args()

    lines = []
    for name, blackouts in (('Normal marker coverage', ()),
                            ('Two 30 s marker outages', OUTAGES)):
        block, cpu_pf, cpu_ekf, bias_err = run_scenario(
            name, blackouts, args.runs)
        lines += block
        print('\n'.join(block), flush=True)
    lines.append(f'Gyro bias estimate error at the end of a mission: '
                 f'{bias_err * 1000:.2f} mrad/s (mean of the last '
                 f'scenario). Compute per 30 Hz step in this Python '
                 f'implementation: particle filter {cpu_pf * 1e3:.3f} ms, '
                 f'three EKFs together {cpu_ekf * 1e3:.3f} ms.')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
