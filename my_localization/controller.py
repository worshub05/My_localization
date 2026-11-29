"""Waypoint path follower for a differential-drive robot. No ROS imports.

Follows a polyline of waypoints (x, y, tag) using the robot's *estimated*
pose, so navigation accuracy depends directly on localization accuracy.

* Along each segment it steers towards a "carrot" a short lookahead
  ahead on the segment (pure-pursuit style), which keeps it on the aisle
  centre line instead of cutting corners into the racks.
* If the heading error is large (at corners) it turns on the spot.
* A tagged waypoint (pick, pack, dock) is a stop: the robot slows,
  stops within ``goal_tol`` and dwells there for ``dwell`` seconds.
"""
import math


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


class PathFollower:

    def __init__(self, waypoints, v_max=0.4, w_max=0.8, lookahead=0.5,
                 k_heading=2.0, turn_threshold=0.35, goal_tol=0.02,
                 dwell=2.0):
        if len(waypoints) < 2:
            raise ValueError('Need at least two waypoints')
        self.wps = list(waypoints)
        self.v_max = v_max
        self.w_max = w_max
        self.lookahead = lookahead
        self.k = k_heading
        self.turn_threshold = turn_threshold
        self.goal_tol = goal_tol
        self.dwell = dwell
        self.i = 1                       # index of the current target
        self.dwell_until = None
        self.done = False

    @property
    def target(self):
        return self.wps[min(self.i, len(self.wps) - 1)]

    def _segment(self):
        a, b = self.wps[self.i - 1], self.wps[self.i]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return a, b, (1.0, 0.0), 0.0
        return a, b, (dx / length, dy / length), length

    def _next_turn(self):
        """Heading change needed at the current target (radians)."""
        if self.i + 1 >= len(self.wps):
            return math.pi
        a, b, c = self.wps[self.i - 1], self.wps[self.i], self.wps[self.i + 1]
        h1 = math.atan2(b[1] - a[1], b[0] - a[0])
        h2 = math.atan2(c[1] - b[1], c[0] - b[0])
        return abs(_wrap(h2 - h1))

    def command(self, pose, t):
        """Return (v, w, events) for the estimated pose at time t.

        events is a list of ('arrived', tag) and ('complete', None).
        """
        events = []
        if self.done:
            return 0.0, 0.0, events
        if self.dwell_until is not None:
            if t < self.dwell_until:
                return 0.0, 0.0, events
            self.dwell_until = None
            self._advance(events)
            if self.done:
                return 0.0, 0.0, events

        x, y, th = pose
        a, b, (ux, uy), length = self._segment()
        is_stop = b[2] is not None
        # Progress along the segment and distance still to go
        s = (x - a[0]) * ux + (y - a[1]) * uy
        remaining = length - s
        dist = math.hypot(b[0] - x, b[1] - y)

        tol = self.goal_tol if is_stop else 0.05
        if length < 1e-9 or remaining <= tol or (is_stop and dist < tol):
            if is_stop:
                self.dwell_until = t + self.dwell
                events.append(('arrived', b[2]))
                return 0.0, 0.0, events
            self._advance(events)
            if self.done:
                return 0.0, 0.0, events
            v, w, more = self.command(pose, t)
            return v, w, events + more

        # Carrot point on the segment, a lookahead ahead of the robot
        s_c = min(max(s, 0.0) + self.lookahead, length)
        cx, cy = a[0] + s_c * ux, a[1] + s_c * uy
        if remaining < self.lookahead:
            cx, cy = b[0], b[1]
        err = _wrap(math.atan2(cy - y, cx - x) - th)

        w = _clip(self.k * err, -self.w_max, self.w_max)
        if abs(err) > self.turn_threshold:
            return 0.0, w, events                       # turn on the spot
        v = self.v_max
        if is_stop or self._next_turn() > math.pi / 4:
            v = min(v, max(0.05, 0.6 * remaining))       # slow down
        v *= math.cos(err)
        return v, w, events

    def _advance(self, events):
        self.i += 1
        if self.i >= len(self.wps):
            self.done = True
            events.append(('complete', None))
