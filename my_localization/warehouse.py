"""Warehouse layout, route planning and marker visibility.

Single source of truth for the warehouse: the Gazebo world is generated
from it (scripts/generate_warehouse_world.py), and the sensor, planner,
offline simulator and plots all use it. Pure Python + NumPy, no ROS.

Layout (metres, world frame; the robot's dock is the origin, facing +x):

    y=9.5  +--------------------------------------------------+ wall
    y=7.5  | aisle 3   . . . . . . . . . . . . . . . . . .    |
           |        [=========== rack 2 ===========]          |
    y=5.0  | aisle 2   . . . . . . . . . . . . . . . . . PACK |
           |        [=========== rack 1 ===========]          |
    y=2.5  | aisle 1   . . . . . . . . . . . . . . . . . .    |
           |        [=========== rack 0 ===========]          |
    y=0.0  | DOCK  aisle 0 . . . . . . . . . . . . . . . .    |
    y=-2   +--------------------------------------------------+
          x=-2    x=1 (cross aisle)   x=2..10 racks    x=11 (cross aisle)

Fiducial markers (AprilTag-style, so each detection carries its ID) sit
on rack faces, rack ends and walls. A marker is seen only if it is in
range, inside the camera's field of view, facing the robot, and not
hidden behind a rack.
"""
import heapq
import itertools
import math

import numpy as np

# ---- Geometry -----------------------------------------------------------
WALLS = (-2.0, 13.0, -2.0, 9.5)          # xmin, xmax, ymin, ymax
WALL_HEIGHT = 1.0
AISLE_Y = (0.0, 2.5, 5.0, 7.5)           # aisle centre lines
CROSS_X = (1.0, 11.0)                    # cross-aisle centre lines
BAY_X = (3.0, 5.0, 7.0, 9.0)             # shelf bay positions along racks
RACK_X = (2.0, 10.0)
RACK_DEPTH = 1.0
RACK_HEIGHT = 2.0
DOCK = (0.0, 0.0)
PACK = (12.0, 5.0)
ROBOT_RADIUS = 0.25                      # conservative footprint radius
MARKER_OFFSET = 0.03                     # marker plate in front of surface
MARKER_HEIGHT = 0.45      # plate centre; clear of the shelf labels (>= 0.84 m)

# Racks as axis-aligned boxes (xmin, xmax, ymin, ymax), between aisles
RACKS = tuple(
    (RACK_X[0], RACK_X[1],
     (AISLE_Y[i] + AISLE_Y[i + 1]) / 2 - RACK_DEPTH / 2,
     (AISLE_Y[i] + AISLE_Y[i + 1]) / 2 + RACK_DEPTH / 2)
    for i in range(len(AISLE_Y) - 1))


def _build_markers():
    """Return (positions (M,2), normals (M,2)); a marker's id = its row."""
    pts, nrm = [], []
    o = MARKER_OFFSET
    for xmin, xmax, ymin, ymax in RACKS:
        yc = (ymin + ymax) / 2
        for x in BAY_X:                                  # long faces
            pts.append((x, ymin - o))
            nrm.append((0.0, -1.0))
            pts.append((x, ymax + o))
            nrm.append((0.0, 1.0))
        pts.append((xmin - o, yc))                       # rack ends
        nrm.append((-1.0, 0.0))
        pts.append((xmax + o, yc))
        nrm.append((1.0, 0.0))
    wx0, wx1, wy0, wy1 = WALLS
    for x in (0.0, 4.0, 8.0, 12.0):                      # south/north walls
        pts.append((x, wy0 + o))
        nrm.append((0.0, 1.0))
        pts.append((x, wy1 - o))
        nrm.append((0.0, -1.0))
    for y in AISLE_Y:                                    # west/east walls
        pts.append((wx0 + o, y))
        nrm.append((1.0, 0.0))
        pts.append((wx1 - o, y))
        nrm.append((-1.0, 0.0))
    return np.array(pts), np.array(nrm)


MARKERS, MARKER_NORMALS = _build_markers()


# ---- Pick slots ---------------------------------------------------------
def _build_pick_slots():
    """Map slot names like 'R1-N2' to the aisle node in front of them.

    R<rack>-<face><bay>: rack 0-2, face S (south) or N (north), bay 1-4.
    """
    slots = {}
    for r in range(len(RACKS)):
        for face, aisle in (('S', r), ('N', r + 1)):
            for b, x in enumerate(BAY_X, start=1):
                slots[f'R{r}-{face}{b}'] = _aisle_node(aisle, x)
    return slots


def _aisle_node(aisle, x):
    return f'a{aisle}_{x:g}'


# ---- Route graph --------------------------------------------------------
GRAPH_X = (CROSS_X[0],) + BAY_X + (CROSS_X[1],)


def _build_graph():
    nodes, edges = {}, {}

    def link(a, b):
        d = math.dist(nodes[a], nodes[b])
        edges.setdefault(a, {})[b] = d
        edges.setdefault(b, {})[a] = d

    for i, y in enumerate(AISLE_Y):
        for x in GRAPH_X:
            nodes[_aisle_node(i, x)] = (x, y)
    for i in range(len(AISLE_Y)):                        # along aisles
        for x0, x1 in zip(GRAPH_X, GRAPH_X[1:]):
            link(_aisle_node(i, x0), _aisle_node(i, x1))
    for x in CROSS_X:                                    # cross aisles
        for i in range(len(AISLE_Y) - 1):
            link(_aisle_node(i, x), _aisle_node(i + 1, x))
    nodes['DOCK'] = DOCK
    nodes['PACK'] = PACK
    link('DOCK', _aisle_node(0, CROSS_X[0]))
    link('PACK', _aisle_node(AISLE_Y.index(PACK[1]), CROSS_X[1]))
    return nodes, edges


NODES, EDGES = _build_graph()
PICK_SLOTS = _build_pick_slots()


def node_of(name):
    """Graph node for a stop name (pick slot, 'DOCK', 'PACK' or node)."""
    if name in PICK_SLOTS:
        return PICK_SLOTS[name]
    if name in NODES:
        return name
    raise KeyError(f'Unknown location: {name}')


def shortest_path(start, goal):
    """Dijkstra over the aisle graph; returns the list of node names."""
    start, goal = node_of(start), node_of(goal)
    dist = {start: 0.0}
    prev = {}
    queue = [(0.0, start)]
    while queue:
        d, u = heapq.heappop(queue)
        if u == goal:
            break
        if d > dist[u]:
            continue
        for v, w in EDGES[u].items():
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                prev[v] = u
                heapq.heappush(queue, (d + w, v))
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return path[::-1]


def path_length(path):
    return sum(math.dist(NODES[a], NODES[b]) for a, b in zip(path, path[1:]))


def leg_length(a, b):
    return path_length(shortest_path(a, b))


def order_picks(picks, start='DOCK', drop='PACK', end='DOCK'):
    """Choose the pick order with the shortest total route.

    Exact (all permutations) for up to 7 picks, nearest neighbour above.
    """
    picks = list(picks)
    for p in picks:
        node_of(p)                                       # validate names
    cost = {}

    def c(a, b):
        if (a, b) not in cost:
            cost[(a, b)] = leg_length(a, b)
        return cost[(a, b)]

    def total(seq):
        stops = [start] + list(seq) + [drop, end]
        return sum(c(a, b) for a, b in zip(stops, stops[1:]))

    if len(picks) <= 7:
        return list(min(itertools.permutations(picks), key=total))
    remaining, seq, here = picks[:], [], start
    while remaining:
        nxt = min(remaining, key=lambda p: c(here, p))
        seq.append(nxt)
        remaining.remove(nxt)
        here = nxt
    return seq


def plan_mission(picks, optimize=True, start='DOCK', drop='PACK',
                 end='DOCK'):
    """Plan the full route start -> picks -> drop -> end.

    Returns (ordered_picks, waypoints); each waypoint is (x, y, tag),
    with tag = the stop's name at a stop and None when passing through.
    Pass-through points that lie on a straight line are dropped.
    """
    seq = order_picks(picks, start, drop, end) if optimize else list(picks)
    stops = list(seq) + [drop, end]
    waypoints = [(*NODES[node_of(start)], None)]
    here = start
    for stop in stops:
        path = shortest_path(here, stop)
        nodes = path[1:] or path[:1]       # same node twice: stop again
        for i, n in enumerate(nodes):
            tag = stop if i == len(nodes) - 1 else None
            waypoints.append((*NODES[n], tag))
        here = stop
    return seq, _drop_collinear(waypoints)


def _drop_collinear(wps):
    out = [wps[0]]
    for i in range(1, len(wps) - 1):
        a, b, c = out[-1], wps[i], wps[i + 1]
        if b[2] is None:
            cross = ((b[0] - a[0]) * (c[1] - b[1])
                     - (b[1] - a[1]) * (c[0] - b[0]))
            dot = ((b[0] - a[0]) * (c[0] - b[0])
                   + (b[1] - a[1]) * (c[1] - b[1]))
            if abs(cross) < 1e-9 and dot > 0:
                continue
        out.append(b)
    out.append(wps[-1])
    return out


# ---- Sensing and collisions --------------------------------------------
def segment_hits_box(p0, p1, box):
    """Liang-Barsky test: does segment p0-p1 cross the box's interior?"""
    xmin, xmax, ymin, ymax = box
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0),
                 (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return t1 - t0 > 1e-9


def visible_markers(pose, max_range=6.0, fov=math.radians(120),
                    max_incidence=math.radians(75)):
    """True (id, range, bearing) of every marker the camera can see."""
    x, y, th = pose
    out = []
    for i, ((mx, my), (nx, ny)) in enumerate(zip(MARKERS, MARKER_NORMALS)):
        dx, dy = mx - x, my - y
        r = math.hypot(dx, dy)
        if r > max_range or r < 1e-6:
            continue
        b = math.atan2(dy, dx) - th
        b = math.atan2(math.sin(b), math.cos(b))
        if abs(b) > fov / 2:
            continue
        # The marker must face the robot at a readable angle
        if (-dx * nx - dy * ny) / r < math.cos(max_incidence):
            continue
        if any(segment_hits_box((x, y), (mx, my), box) for box in RACKS):
            continue
        out.append((i, r, b))
    return out


def in_collision(x, y, radius=ROBOT_RADIUS):
    """True if a disc at (x, y) touches a rack or leaves the walls."""
    wx0, wx1, wy0, wy1 = WALLS
    if x - radius < wx0 or x + radius > wx1:
        return True
    if y - radius < wy0 or y + radius > wy1:
        return True
    for xmin, xmax, ymin, ymax in RACKS:
        cx = min(max(x, xmin), xmax)
        cy = min(max(y, ymin), ymax)
        if math.hypot(x - cx, y - cy) < radius:
            return True
    return False
