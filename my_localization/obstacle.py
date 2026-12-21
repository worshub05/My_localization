"""LiDAR stop zone: limit forward speed when something is ahead. No ROS.

The zone is a corridor slightly wider than the robot. An obstacle inside it
slows the robot from ``slow_gap`` and stops it at ``stop_gap``, both measured
from the front bumper. Turning and reversing are never limited.
"""
import math

LIDAR_X = 0.22          # m, LiDAR ahead of the robot centre
FRONT_X = 0.30          # m, front bumper ahead of the robot centre
HALF_WIDTH = 0.36       # m, robot half width (0.26) plus 0.10 margin


def gap_ahead(ranges, angle_min, angle_step, range_min=0.1,
              half_width=HALF_WIDTH, min_points=3):
    """Free distance (m) from the bumper to the nearest thing in the zone.

    ``min_points`` beams must agree, so one stray beam cannot stop the robot.
    Returns inf when the zone is empty.
    """
    gaps = []
    for i, r in enumerate(ranges):
        if r == -math.inf:              # closer than the sensor can measure
            r = range_min
        if not math.isfinite(r):
            continue
        a = angle_min + i * angle_step
        x = LIDAR_X + r * math.cos(a)
        if x > LIDAR_X and abs(r * math.sin(a)) <= half_width:
            gaps.append(x - FRONT_X)
    if len(gaps) < min_points:
        return math.inf
    return sorted(gaps)[min_points - 1]


class SpeedLimiter:
    """Turn a commanded forward speed into a safe one."""

    def __init__(self, stop_gap=0.30, slow_gap=0.80, v_max=0.4, v_min=0.08,
                 release=0.05):
        self.stop_gap = stop_gap
        self.slow_gap = slow_gap
        self.v_max = v_max
        self.v_min = v_min              # creep speed just before stopping
        self.release = release          # extra room needed to restart
        self.blocked = False

    def limit(self, v, gap):
        limit_gap = self.stop_gap + (self.release if self.blocked else 0.0)
        self.blocked = gap <= limit_gap
        if v <= 0.0:
            return v
        if self.blocked:
            return 0.0
        if gap >= self.slow_gap:
            return v
        part = (gap - self.stop_gap) / (self.slow_gap - self.stop_gap)
        return min(v, max(self.v_min, self.v_max * part))
