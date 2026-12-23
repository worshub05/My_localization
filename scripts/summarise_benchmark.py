#!/usr/bin/env python3
"""Table of all benchmark runs: results/benchmark/summary.md."""
import glob
import json
import os
import re

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'benchmark')


def main():
    files = sorted(glob.glob(os.path.join(OUT, 'seed*.json')),
                   key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    lines = ['| Seed | Found | False alarms | Audit s | Max pose error m | '
             'Placed | Place error m | Arm contacts |', '|---' * 8 + '|']
    found = total = alarms = placed = 0
    for path in files:
        with open(path) as f:
            r = json.load(f)
        with open(path[:-4] + 'contacts') as f:
            contacts = f.read().strip()
        d = r.get('delivery', {})
        err = d.get('error_m')
        pose = max((s['pose_error_m'] for s in r['stops']), default=0.0)
        found += r['discrepancies_found']
        total += r['discrepancies_in_scope']
        alarms += r['false_alarms']
        placed += bool(d.get('placed'))
        lines.append(
            f'| {os.path.basename(path)[4:-5]} | {r["discrepancies_found"]}/'
            f'{r["discrepancies_in_scope"]} | {r["false_alarms"]} | '
            f'{r["duration_s"]:.0f} | {pose:.3f} | '
            f'{"yes" if d.get("placed") else "no"} | '
            f'{"-" if err is None else f"{err:.3f}"} | {contacts} |')
    lines += ['', f'Runs: {len(files)}. Discrepancies found: {found}/{total}. '
              f'False alarms: {alarms}. Parcels placed: {placed}/{len(files)}.']
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, 'summary.md'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
