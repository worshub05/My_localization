#!/usr/bin/env python3
"""Plot a warehouse mission and compute localization / picking metrics.

Usage (from the package folder):
    # one run (Gazebo or offline)
    python3 scripts/plot_warehouse.py results/warehouse/pf
    # PF navigation vs odometry-only navigation
    python3 scripts/plot_warehouse.py results/warehouse/pf \\
        --compare results/warehouse/odom

Each run folder holds trajectory_log.csv, picks.csv, route.csv and
summary.txt (written by logger_node or scripts/offline_sim.py).

Outputs, in the parent folder of the first run unless --out is given:
    warehouse_trajectory.png/.pdf   map, route and trajectories
    warehouse_errors.png/.pdf       localization error over time
    navigation_comparison.png/.pdf  only with --compare
    warehouse_metrics.txt
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from my_localization import warehouse as wh  # noqa: E402

# Colour-blind-safe palette (Okabe-Ito); line styles also differ.
C_GT, C_DR, C_PF = '#222222', '#D55E00', '#0072B2'
C_RACK, C_RACK_EDGE = '#F2DCC8', '#B9875C'
C_ROUTE, C_MARKER = '#9A9A9A', '#333333'
C_DOCK, C_PACK, C_SLOT = '#2E9E5B', '#3A6FD8', '#E3B505'


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ---- loading -------------------------------------------------------------
def load_run(folder):
    run = {'name': os.path.basename(os.path.normpath(folder))}
    run['traj'] = np.genfromtxt(os.path.join(folder, 'trajectory_log.csv'),
                                delimiter=',', names=True)
    picks = os.path.join(folder, 'picks.csv')
    run['picks'] = []
    if os.path.exists(picks):
        with open(picks) as f:
            for r in csv.DictReader(f):
                run['picks'].append({k: (v if k == 'name' else float(v))
                                     for k, v in r.items()})
    route = os.path.join(folder, 'route.csv')
    run['route'] = []
    if os.path.exists(route):
        with open(route) as f:
            run['route'] = [(float(r['x']), float(r['y']), r['tag'] or None)
                            for r in csv.DictReader(f)]
    run['summary'] = {}
    summary = os.path.join(folder, 'summary.txt')
    if os.path.exists(summary):
        for line in open(summary):
            if ':' in line:
                k, v = line.split(':', 1)
                run['summary'][k.strip()] = v.strip()
    return run


# ---- map -----------------------------------------------------------------
def draw_map(ax, waypoints=None, show_ids=True):
    """Draw walls, racks, markers, stations and (optionally) the route."""
    wx0, wx1, wy0, wy1 = wh.WALLS
    ax.add_patch(Rectangle((wx0, wy0), wx1 - wx0, wy1 - wy0, fill=False,
                           lw=2.0, ec='#7A7A7A', zorder=1))
    for i, (x0, x1, y0, y1) in enumerate(wh.RACKS):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=C_RACK,
                               ec=C_RACK_EDGE, lw=1.0, zorder=1))
        if show_ids:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, f'Rack {i}', ha='center',
                    va='center', fontsize=8, color='#8A5A30', zorder=2)
    ax.scatter(wh.MARKERS[:, 0], wh.MARKERS[:, 1], marker='s', s=10,
               color=C_MARKER, zorder=3, label='Fiducial markers')
    slots = sorted({wh.NODES[n] for n in wh.PICK_SLOTS.values()})
    ax.scatter([p[0] for p in slots], [p[1] for p in slots], marker='s',
               s=40, fc='none', ec=C_SLOT, lw=1.2, zorder=2)
    for (x, y), c, s, name in ((wh.DOCK, C_DOCK, 0.7, 'DOCK'),
                               (wh.PACK, C_PACK, 1.0, 'PACK')):
        ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc=c,
                               alpha=0.25, ec=c, zorder=1))
        ax.text(x, y - s / 2 - 0.15, name, ha='center', va='top',
                fontsize=8, color=c, fontweight='bold', zorder=2)
    if waypoints:
        ax.plot([w[0] for w in waypoints], [w[1] for w in waypoints],
                ls=(0, (1, 2)), color=C_ROUTE, lw=1.2, zorder=2,
                label='Planned route')
    ax.set_xlim(wx0 - 0.5, wx1 + 0.5)
    ax.set_ylim(wy0 - 0.6, wy1 + 0.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('y position (m)')
    ax.grid(True, color='#E6E6E6', lw=0.6, zorder=0)


def label_stops(ax, picks):
    k = 0
    for p in picks:
        if p['name'] in ('PACK', 'DOCK'):
            continue
        k += 1
        ax.annotate(f"{k}: {p['name']}", (p['target_x'], p['target_y']),
                    xytext=(0, 9), textcoords='offset points', ha='center',
                    fontsize=7.5, color='#5C4A00', zorder=9,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white',
                              ec='none', alpha=0.85))


# ---- metrics -------------------------------------------------------------
def metrics(run):
    d = run['traj']
    out = {}
    for key in ('pf', 'dr'):
        e = np.hypot(d[f'{key}_x'] - d['gt_x'], d[f'{key}_y'] - d['gt_y'])
        h = np.degrees(np.abs(wrap(d[f'{key}_th'] - d['gt_th'])))
        out[key] = {'rmse': float(np.sqrt(np.mean(e ** 2))),
                    'max': float(e.max()), 'final': float(e[-1]),
                    'h_rmse': float(np.sqrt(np.mean(h ** 2))), 'err': e}
    stops = [math.hypot(p['gt_x'] - p['target_x'], p['gt_y'] - p['target_y'])
             for p in run['picks']]
    out['stops'] = stops
    out['distance'] = float(np.sum(np.hypot(np.diff(d['gt_x']),
                                            np.diff(d['gt_y']))))
    out['duration'] = float(d['t'][-1] - d['t'][0])
    return out


def metrics_text(run, m):
    s = run['summary']
    planned = len([w for w in run['route'] if w[2]])
    lines = [f"Run: {run['name']}  (navigating on: "
             f"{s.get('pose_source', run['name'])})",
             f"Status: {s.get('status', 'unknown')}  |  stops reached: "
             f"{len(run['picks'])}/{planned}  |  mission time: "
             f"{s.get('mission_time_s', '?')} s",
             f"Distance driven: {m['distance']:.1f} m  |  pick order: "
             f"{s.get('pick_order', '')}", '',
             f"{'Localization error':28s}{'RMSE':>8s}{'Max':>8s}"
             f"{'Final':>8s}{'Hdg RMSE':>10s}"]
    for key, name in (('dr', 'Dead reckoning (odometry)'),
                      ('pf', 'Particle filter')):
        v = m[key]
        lines.append(f'{name:28s}{v["rmse"]:8.3f}{v["max"]:8.3f}'
                     f'{v["final"]:8.3f}{v["h_rmse"]:9.2f}°')
    if m['stops']:
        st = np.array(m['stops'])
        lines += ['', f'Stop accuracy (true position vs target): mean '
                  f'{st.mean():.3f} m, max {st.max():.3f} m over '
                  f'{len(st)} stops']
    return '\n'.join(lines)


# ---- figures -------------------------------------------------------------
def fig_trajectory(run, m, path):
    d = run['traj']
    fig, ax = plt.subplots(figsize=(8.6, 5.9))
    draw_map(ax, run['route'])
    ax.plot(d['dr_x'], d['dr_y'], color=C_DR, lw=1.5, ls='--', zorder=5,
            label='Dead reckoning (odometry only)')
    ax.plot(d['gt_x'], d['gt_y'], color=C_GT, lw=2.0, zorder=6,
            label='Ground truth (simulator)')
    ax.plot(d['pf_x'], d['pf_y'], color=C_PF, lw=1.5, ls='-.', zorder=7,
            label='Particle filter estimate')
    label_stops(ax, run['picks'])
    ax.set_title('Warehouse order picking: estimated vs ground-truth '
                 f"trajectory\nLocalization RMSE: particle filter "
                 f"{m['pf']['rmse']:.3f} m, odometry only "
                 f"{m['dr']['rmse']:.3f} m", fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=3,
              fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, path)


def fig_errors(run, m, path):
    t = run['traj']['t']
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.0, 5.4), sharex=True,
                                 gridspec_kw={'height_ratios': [2, 1]})
    a1.plot(t, m['dr']['err'], color=C_DR, lw=1.6, ls='--',
            label='Dead reckoning')
    a1.plot(t, m['pf']['err'], color=C_PF, lw=1.6, label='Particle filter')
    for p in run['picks']:
        a1.axvline(p['t'], color='#CCCCCC', lw=0.8, zorder=0)
    a1.set_ylabel('Position error (m)')
    a1.set_title('Localization error vs ground truth (grey lines: stops)')
    a1.grid(True, color='#E6E6E6', lw=0.6)
    a1.legend(fontsize=9, loc='upper left')
    a2.plot(t, m['pf']['err'], color=C_PF, lw=1.4)
    a2.set_ylabel('PF error (m)')
    a2.set_xlabel('Time (s)')
    a2.grid(True, color='#E6E6E6', lw=0.6)
    a2.set_ylim(0, max(0.05, float(m['pf']['err'].max()) * 1.15))
    fig.tight_layout()
    save(fig, path)


def fig_compare(run_a, run_b, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    for ax, run, title in ((axes[0], run_a, 'Navigating on particle filter '
                            'estimate'),
                           (axes[1], run_b, 'Navigating on odometry only')):
        d = run['traj']
        draw_map(ax, run['route'], show_ids=False)
        ax.plot(d['gt_x'], d['gt_y'], color=C_GT, lw=1.8, zorder=6,
                label='True path')
        for p in run['picks']:
            ax.plot([p['target_x'], p['gt_x']], [p['target_y'], p['gt_y']],
                    color=C_DR, lw=1.2, zorder=7)
        ax.scatter([p['gt_x'] for p in run['picks']],
                   [p['gt_y'] for p in run['picks']], s=22, color=C_GT,
                   zorder=8, label='Where it stopped')
        status = run['summary'].get('status', '')
        if status and status != 'complete':
            ax.plot(d['gt_x'][-1], d['gt_y'][-1], 'X', color=C_DR, ms=13,
                    mec='white', zorder=9, label=f'Mission failed ({status})')
        st = metrics(run)['stops']
        planned = len([w for w in run['route'] if w[2]])
        sub = (f"{len(run['picks'])}/{planned} stops, mean stop error "
               f"{np.mean(st):.2f} m" if st else 'no stops reached')
        ax.set_title(f'{title}\n{sub}', fontsize=10)
        ax.legend(loc='upper left', fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    save(fig, path)


def save(fig, path):
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('run', help='run folder, e.g. results/warehouse/pf')
    ap.add_argument('--compare', help='second run folder (e.g. odom)')
    ap.add_argument('--out', help='output folder')
    args = ap.parse_args()

    run = load_run(args.run)
    out = args.out or os.path.dirname(os.path.abspath(args.run))
    os.makedirs(out, exist_ok=True)
    m = metrics(run)
    text = metrics_text(run, m)
    fig_trajectory(run, m, os.path.join(out, 'warehouse_trajectory'))
    fig_errors(run, m, os.path.join(out, 'warehouse_errors'))
    if args.compare:
        other = load_run(args.compare)
        text += '\n\n' + metrics_text(other, metrics(other))
        fig_compare(run, other, os.path.join(out, 'navigation_comparison'))
    print(text)
    with open(os.path.join(out, 'warehouse_metrics.txt'), 'w') as f:
        f.write(text + '\n')
    print(f'\nSaved plots and metrics to {out}')


if __name__ == '__main__':
    main()
