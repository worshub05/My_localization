#!/usr/bin/env python3
"""Repeat the warehouse mission over many random seeds (no ROS needed).

Compares navigating on the particle filter estimate, on odometry alone,
and on the true pose (an upper bound for the controller), and writes a
Markdown table to results/offline/benchmark.md.

Usage:
    python3 scripts/benchmark_offline.py --runs 20
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_sim import DEFAULT_ORDERS, run_mission  # noqa: E402

LABELS = {'pf': 'Particle filter', 'odom': 'Odometry only',
          'truth': 'True pose (upper bound)'}


def summarise(source, runs):
    done = [r for r in runs if r['status'] == 'complete']
    planned = 2 + len(DEFAULT_ORDERS)
    stops = [math.dist(p[2:4], p[4:6]) for r in runs for p in r['picks']]
    reached = sum(len(r['picks']) for r in runs)
    rmse = []
    for r in runs:
        tr = np.array([row[1:] for row in r['traj']], dtype=float)
        e2 = (tr[:, 6] - tr[:, 0]) ** 2 + (tr[:, 7] - tr[:, 1]) ** 2
        rmse.append(math.sqrt(e2.mean()))
    times = [r['time'] for r in done]
    return (f"| {LABELS[source]} | {len(done)}/{len(runs)} | "
            f"{reached}/{planned * len(runs)} | "
            f"{np.mean(stops):.3f} | {np.max(stops):.3f} | "
            f"{np.mean(rmse):.3f} | "
            f"{np.mean(times):.0f} |" if times else
            f"| {LABELS[source]} | 0/{len(runs)} | "
            f"{reached}/{planned * len(runs)} | {np.mean(stops):.3f} | "
            f"{np.max(stops):.3f} | {np.mean(rmse):.3f} | n/a |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--out', default=os.path.join('results', 'offline',
                                                  'benchmark.md'))
    args = ap.parse_args()

    lines = [f'Offline benchmark: {args.runs} missions per row '
             f"(orders {', '.join(DEFAULT_ORDERS)}; route 60 m, 6 stops).",
             '', '| Navigation pose | Missions completed | Stops reached | '
             'Mean stop error (m) | Max stop error (m) | '
             'PF localization RMSE (m) | Mean mission time (s) |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for source in ('pf', 'odom', 'truth'):
        runs = [run_mission(pose_source=source, seed=s)
                for s in range(1, args.runs + 1)]
        lines.append(summarise(source, runs))
        print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
