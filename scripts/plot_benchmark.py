#!/usr/bin/env python3
"""Plots of the 10-seed Gazebo benchmark: results/benchmark/benchmark.png."""
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'benchmark')
# Placement error (m) of the five runs made before the fix, from their logs.
# Seeds 1, 1 (repeat), 2, 3, 4.
BEFORE = [0.413, 0.068, 0.079, 0.478, 0.066]
LIMIT = 0.10                     # a parcel within this distance counts as placed
BLUE, RED, GREY = '#2a6fdb', '#d1495b', '#666666'


def main():
    runs = {}
    for path in glob.glob(os.path.join(OUT, 'seed*.json')):
        with open(path) as f:
            runs[int(re.findall(r'\d+', os.path.basename(path))[0])] = json.load(f)
    seeds = sorted(runs)
    after = [runs[s]['delivery']['error_m'] for s in seeds]

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    a = ax[0][0]
    for x, (values, colour) in enumerate(((BEFORE, RED), (after, BLUE))):
        spread = [x + 0.05 * (i - (len(values) - 1) / 2) for i in range(len(values))]
        a.plot(spread, values, 'o', color=colour)
    a.axhline(LIMIT, ls='--', color=GREY)
    a.text(1.45, LIMIT + 0.01, 'pass limit', ha='right', color=GREY)
    a.set_xticks([0, 1], [f'before fix ({len(BEFORE)} runs)',
                          f'after fix ({len(after)} runs)'])
    a.set_xlim(-0.5, 1.5)
    a.set_ylabel('m')
    a.set_title('Parcel placement error')

    a = ax[0][1]
    a.bar(seeds, [1000 * v for v in after], color=BLUE)
    a.set_ylabel('mm')
    a.set_title('Placement error after fix, by seed')

    a = ax[1][0]
    errors = [[100 * s['pose_error_m'] for s in runs[k]['stops']] for k in seeds]
    a.boxplot(errors, positions=seeds)
    a.set_ylim(bottom=0)
    a.set_ylabel('cm')
    a.set_title('Position estimate error at audit stops')

    a = ax[1][1]
    a.bar(seeds, [runs[k]['duration_s'] for k in seeds], color=BLUE)
    a.set_ylabel('s (simulated)')
    a.set_title('Audit duration')

    for a in (ax[0][1], ax[1][0], ax[1][1]):
        a.set_xlabel('seed')
        a.set_xticks(seeds, seeds)
    found = sum(r['discrepancies_found'] for r in runs.values())
    total = sum(r['discrepancies_in_scope'] for r in runs.values())
    placed = sum(r['delivery']['placed'] for r in runs.values())
    fig.suptitle(f'Gazebo benchmark: {found}/{total} discrepancies found, '
                 f'{placed}/{len(seeds)} parcels placed')
    fig.tight_layout()
    path = os.path.join(OUT, 'benchmark.png')
    fig.savefig(path, dpi=150)
    print(f'Wrote {os.path.normpath(path)}')


if __name__ == '__main__':
    main()
