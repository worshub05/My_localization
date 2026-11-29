#!/usr/bin/env python3
"""Generate worlds/warehouse_world.sdf from my_localization/warehouse.py.

The warehouse layout is defined once in warehouse.py; this script turns
it into a Gazebo world (gz-sim, Harmonic / ROS 2 Jazzy plugin names) so
the racks and fiducial markers in simulation always match the planner
and sensor model.

Two robots are available: diff (from landmark_world.sdf) and forklift
(scripts/forklift_model.py).

Usage (from the package folder):
    python3 scripts/generate_warehouse_world.py              # diff robot
    python3 scripts/generate_warehouse_world.py --robot forklift
"""
import argparse
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_localization import warehouse as wh  # noqa: E402

COLORS = {
    'rack': '0.85 0.45 0.10 1',
    'wall': '0.75 0.75 0.78 1',
    'tag_bg': '1 1 1 1',
    'tag_fg': '0.05 0.05 0.05 1',
    'dock': '0.10 0.70 0.30 1',
    'pack': '0.10 0.40 0.90 1',
    'slot': '0.95 0.80 0.10 1',
}


PLUGINS = '\n'.join(
    f'    <plugin filename="gz-sim-{f}-system" '
    f'name="gz::sim::systems::{n}"/>'
    for f, n in (('physics', 'Physics'), ('user-commands', 'UserCommands'),
                 ('scene-broadcaster', 'SceneBroadcaster')))

PLANE = ('<geometry><plane><normal>0 0 1</normal><size>40 40</size>'
         '</plane></geometry>')
GROUND = (f'        <collision name="c">{PLANE}</collision>\n'
          f'        <visual name="v">{PLANE}\n'
          '          <material><ambient>0.55 0.55 0.55 1</ambient>'
          '<diffuse>0.55 0.55 0.55 1</diffuse></material></visual>')


def box(name, x, y, z, sx, sy, sz, color, collide=True):
    collision = (f'<collision name="c"><geometry><box><size>{sx} {sy} {sz}'
                 f'</size></box></geometry></collision>') if collide else ''
    return (f'    <model name="{name}"><static>true</static>'
            f'<pose>{x:g} {y:g} {z:g} 0 0 0</pose><link name="l">'
            f'{collision}<visual name="v"><geometry><box><size>{sx} {sy} '
            f'{sz}</size></box></geometry><material><ambient>{color}'
            f'</ambient><diffuse>{color}</diffuse></material></visual>'
            f'</link></model>')


def marker(i, x, y, nx, ny):
    """White plate with a black square on top: an AprilTag stand-in."""
    z = wh.MARKER_HEIGHT
    w_bg, w_fg, t = 0.34, 0.24, 0.01
    sx_bg, sy_bg = (t, w_bg) if nx else (w_bg, t)
    sx_fg, sy_fg = (t, w_fg) if nx else (w_fg, t)
    fx, fy = x + nx * 0.006, y + ny * 0.006
    return (f'    <model name="tag_{i}"><static>true</static>'
            f'<pose>{x:g} {y:g} {z:g} 0 0 0</pose><link name="l">'
            f'<visual name="bg"><geometry><box><size>{sx_bg} {sy_bg} {w_bg}'
            f'</size></box></geometry><material><ambient>{COLORS["tag_bg"]}'
            f'</ambient><diffuse>{COLORS["tag_bg"]}</diffuse></material>'
            f'</visual><visual name="fg"><pose>{fx - x:g} {fy - y:g} 0 0 0 0'
            f'</pose><geometry><box><size>{sx_fg} {sy_fg} {w_fg}</size></box>'
            f'</geometry><material><ambient>{COLORS["tag_fg"]}</ambient>'
            f'<diffuse>{COLORS["tag_fg"]}</diffuse></material></visual>'
            f'</link></model>')


def robot_block(robot='diff'):
    if robot == 'forklift':
        from forklift_model import forklift_block
        return forklift_block()
    src = open(os.path.join(ROOT, 'worlds', 'landmark_world.sdf')).read()
    start = src.index('    <model name="diff_bot">')
    end = src.index('    </model>', start) + len('    </model>')
    block = src[start:end]
    # landmark_world.sdf uses the Ignition Fortress plugin names
    block = re.sub(r'ignition-gazebo-([a-z-]+)-system', r'gz-sim-\1-system',
                   block)
    return block.replace('ignition::gazebo::systems::', 'gz::sim::systems::')


def build(robot='diff'):
    parts = []
    wx0, wx1, wy0, wy1 = wh.WALLS
    t, h = 0.2, wh.WALL_HEIGHT
    cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
    lx, ly = wx1 - wx0 + 2 * t, wy1 - wy0
    parts += [box('wall_s', cx, wy0 - t / 2, h / 2, lx, t, h, COLORS['wall']),
              box('wall_n', cx, wy1 + t / 2, h / 2, lx, t, h, COLORS['wall']),
              box('wall_w', wx0 - t / 2, cy, h / 2, t, ly, h, COLORS['wall']),
              box('wall_e', wx1 + t / 2, cy, h / 2, t, ly, h, COLORS['wall'])]
    for i, (xmin, xmax, ymin, ymax) in enumerate(wh.RACKS):
        parts.append(box(f'rack_{i}', (xmin + xmax) / 2, (ymin + ymax) / 2,
                         wh.RACK_HEIGHT / 2, xmax - xmin, ymax - ymin,
                         wh.RACK_HEIGHT, COLORS['rack']))
    for i, ((x, y), (nx, ny)) in enumerate(zip(wh.MARKERS,
                                               wh.MARKER_NORMALS)):
        parts.append(marker(i, x, y, nx, ny))
    # Floor markings (visual only): dock, packing station, pick spots
    parts.append(box('dock_pad', *wh.DOCK, 0.003, 0.7, 0.7, 0.005,
                     COLORS['dock'], collide=False))
    parts.append(box('pack_pad', *wh.PACK, 0.003, 1.0, 1.0, 0.005,
                     COLORS['pack'], collide=False))
    for n in sorted(set(wh.PICK_SLOTS.values())):
        x, y = wh.NODES[n]
        parts.append(box(f'spot_{n}', x, y, 0.003, 0.3, 0.3, 0.005,
                         COLORS['slot'], collide=False))

    plugins, ground = PLUGINS, GROUND
    return f'''<?xml version="1.0" ?>
<!-- Generated by scripts/generate_warehouse_world.py - do not edit. -->
<sdf version="1.8">
  <world name="warehouse_world">
{plugins}

    <light type="directional" name="sun">
      <pose>0 0 10 0 0 0</pose><direction>-0.5 0.1 -0.9</direction>
      <diffuse>0.9 0.9 0.9 1</diffuse>
    </light>

    <model name="ground">
      <static>true</static>
      <link name="link">
{ground}
      </link>
    </model>

{chr(10).join(parts)}

{robot_block(robot)}
  </world>
</sdf>
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', choices=('diff', 'forklift'), default='diff')
    args = ap.parse_args()
    name = ('warehouse_world.sdf' if args.robot == 'diff'
            else 'warehouse_forklift.sdf')
    out = os.path.join(ROOT, 'worlds', name)
    with open(out, 'w') as f:
        f.write(build(args.robot))
    print(f'Wrote {os.path.normpath(out)} ({args.robot} robot, '
          f'{len(wh.RACKS)} racks, {len(wh.MARKERS)} markers)')


if __name__ == '__main__':
    main()
