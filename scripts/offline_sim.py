#!/usr/bin/env python3
"""Run the warehouse order-picking mission without ROS or Gazebo.

Uses exactly the same modules as the ROS nodes (warehouse map, noisy
odometry, marker sensor model, particle filter, path follower), with a
simple unicycle model in place of Gazebo's physics. Useful for quick
experiments, tests and the README demo.

Usage:
    python3 scripts/offline_sim.py                       # PF navigation
    python3 scripts/offline_sim.py --pose-source odom    # odometry only
    python3 scripts/offline_sim.py --gif docs/demo.gif   # animated demo

Writes trajectory_log.csv, picks.csv, route.csv and summary.txt to
results/offline/<pose-source>/ (same format as the ROS logger), so
scripts/plot_warehouse.py works on either.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from my_localization import warehouse as wh  # noqa: E402
from my_localization.controller import PathFollower  # noqa: E402
from my_localization.motion import (  # noqa: E402
    NoisyOdometry, is_still, odom_increment, wrap)
from my_localization.pf_core import ParticleFilter  # noqa: E402

DEFAULT_ORDERS = ['R0-S2', 'R1-S3', 'R2-S1', 'R2-N4']


def run_mission(orders=DEFAULT_ORDERS, pose_source='pf', seed=1,
                dt=1.0 / 30, start_delay=3.0, timeout=600.0,
                sensor_rate=5.0, range_std=0.10, bearing_std=0.05,
                record_every=None):
    """Simulate one mission. Returns a dict of logs and a status string."""
    rng = np.random.default_rng(seed + 1000)
    seq, wps = wh.plan_mission(orders)
    follower = PathFollower(wps)
    noisy = NoisyOdometry(seed=42 + seed)
    pf = ParticleFilter(wh.MARKERS, init_pose=(*wh.DOCK, 0.0),
                        seed=seed)

    true = [wh.DOCK[0], wh.DOCK[1], 0.0]
    v_act = w_act = 0.0
    tau = 0.15                                  # actuator lag (s)
    dr = noisy.step(tuple(true))
    prev_dr = dr
    sensor_every = max(1, round(1.0 / (sensor_rate * dt)))
    log_every = max(1, round(0.1 / dt))

    traj, picks, frames = [], [], []
    status = 'timeout'
    step = 0
    t = 0.0
    while t < timeout:
        # --- localization --------------------------------------------
        inc = odom_increment(prev_dr, dr)
        if not is_still(*inc):
            pf.predict(*inc)
        prev_dr = dr
        if step % sensor_every == 0:
            obs = [(i, r + rng.normal(0, range_std),
                    wrap(b + rng.normal(0, bearing_std)))
                   for i, r, b in wh.visible_markers(tuple(true))]
            pf.update(obs)
        px, py, pth, _ = pf.estimate()

        # --- control -----------------------------------------------
        est = {'pf': (px, py, pth), 'odom': dr,
               'truth': tuple(true)}[pose_source]
        v_cmd = w_cmd = 0.0
        if t >= start_delay:
            v_cmd, w_cmd, events = follower.command(est, t)
            for kind, tag in events:
                if kind == 'arrived':
                    tx, ty = wh.NODES[wh.node_of(tag)]
                    picks.append((t, tag, tx, ty, *true[:2], px, py,
                                  *dr[:2]))
            if follower.done:
                status = 'complete'
                break

        # --- robot motion (unicycle with first-order actuator lag) ----
        a = dt / (tau + dt)
        v_act += a * (v_cmd - v_act)
        w_act += a * (w_cmd - w_act)
        true[0] += v_act * dt * math.cos(true[2] + w_act * dt / 2)
        true[1] += v_act * dt * math.sin(true[2] + w_act * dt / 2)
        true[2] = wrap(true[2] + w_act * dt)
        if wh.in_collision(true[0], true[1]):
            status = 'collision'
            break
        dr = noisy.step(tuple(true))     # clean wheel odometry -> noisy

        if step % log_every == 0:
            traj.append((round(t, 3), *true, *dr, px, py, pth))
        if record_every and step % round(record_every / dt) == 0:
            sub = pf.p[::4, :2].copy()
            seen = [i for i, _, _ in wh.visible_markers(tuple(true))]
            frames.append((t, tuple(true), (px, py, pth), tuple(dr), sub,
                           seen))
        step += 1
        t += dt

    traj.append((round(t, 3), *true, *dr, px, py, pth))
    return {'orders': seq, 'waypoints': wps, 'traj': traj, 'picks': picks,
            'status': status, 'time': t, 'frames': frames}


def save_run(res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'trajectory_log.csv'), 'w',
              newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'gt_x', 'gt_y', 'gt_th', 'dr_x', 'dr_y', 'dr_th',
                    'pf_x', 'pf_y', 'pf_th'])
        for row in res['traj']:
            w.writerow([f'{v:.5f}' if isinstance(v, float) else v
                        for v in row])
    with open(os.path.join(out_dir, 'picks.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'name', 'target_x', 'target_y', 'gt_x', 'gt_y',
                    'pf_x', 'pf_y', 'dr_x', 'dr_y'])
        for row in res['picks']:
            w.writerow([f'{v:.4f}' if isinstance(v, float) else v
                        for v in row])
    with open(os.path.join(out_dir, 'route.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['x', 'y', 'tag'])
        for x, y, tag in res['waypoints']:
            w.writerow([x, y, tag or ''])
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write(f"status: {res['status']}\n")
        f.write(f"mission_time_s: {res['time']:.1f}\n")
        f.write(f"pick_order: {' '.join(res['orders'])}\n")


def make_gif(res, path, fps=12):
    """Animated top-down view: true pose, PF estimate, particles."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    sys.path.insert(0, os.path.dirname(__file__))
    from plot_warehouse import draw_map

    from matplotlib.collections import LineCollection

    frames = res['frames']
    traj = np.array([r[1:3] for r in res['traj']])
    times = [r[0] for r in res['traj']]
    fig, ax = plt.subplots(figsize=(7.4, 5.3), dpi=90)
    draw_map(ax, res['waypoints'], show_ids=False)
    sight = LineCollection([], colors='#009E73', linewidths=0.9, zorder=4,
                           label='Camera sees marker')
    ax.add_collection(sight)
    parts = ax.scatter([], [], s=3, color='#56B4E9', alpha=0.6, zorder=5,
                       label='Particles')
    gt_line, = ax.plot([], [], color='#222222', lw=1.5, zorder=6,
                       label='True path')
    dr_dot, = ax.plot([], [], 'X', color='#D55E00', ms=9, mec='white',
                      zorder=7, label='Odometry-only estimate')
    robot, = ax.plot([], [], 'o', color='#222222', ms=6, zorder=8)
    est, = ax.plot([], [], 'o', color='#0072B2', ms=11, mfc='none', mew=2,
                   zorder=9, label='Particle filter estimate')
    title = ax.set_title('Warehouse order picking\nPF error')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3,
              fontsize=7.5, frameon=False)
    fig.tight_layout()

    def update(k):
        t, true, (px, py, _), dr, sub, seen = frames[k]
        n = int(np.searchsorted(times, t))
        gt_line.set_data(traj[:n + 1, 0], traj[:n + 1, 1])
        sight.set_segments([[true[:2], wh.MARKERS[i]] for i in seen])
        parts.set_offsets(sub)
        robot.set_data([true[0]], [true[1]])
        est.set_data([px], [py])
        dr_dot.set_data([dr[0]], [dr[1]])
        err = math.hypot(px - true[0], py - true[1])
        derr = math.hypot(dr[0] - true[0], dr[1] - true[1])
        title.set_text(f'Warehouse order picking   t = {t:5.1f} s\n'
                       f'PF error {err:.2f} m   |   odometry error '
                       f'{derr:.2f} m')
        return parts, gt_line, robot, est, dr_dot, title, sight

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--orders', default=','.join(DEFAULT_ORDERS),
                    help='comma-separated pick slots, e.g. R0-S2,R1-N3')
    ap.add_argument('--pose-source', default='pf',
                    choices=['pf', 'odom', 'truth'])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None, help='output folder')
    ap.add_argument('--gif', default=None, help='write an animated GIF')
    args = ap.parse_args()

    orders = [o.strip() for o in args.orders.split(',') if o.strip()]
    res = run_mission(orders, args.pose_source, args.seed,
                      record_every=1.0 if args.gif else None)
    out = args.out or os.path.join('results', 'offline', args.pose_source)
    save_run(res, out)
    print(f"{res['status']} in {res['time']:.1f} s, "
          f"{len(res['picks'])} stops reached, order: "
          f"{' '.join(res['orders'])}")
    print(f'Saved logs to {out}')
    if args.gif:
        make_gif(res, args.gif)
        print(f'Saved {args.gif}')


if __name__ == '__main__':
    main()
