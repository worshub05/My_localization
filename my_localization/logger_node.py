"""Log ground truth, dead reckoning and particle filter poses to CSV.

At a fixed rate, records the latest pose from each topic on one row, so
all three are compared at the same simulation time:
    trajectory_log.csv: t, gt_x, gt_y, gt_th, dr_x, dr_y, dr_th,
                        pf_x, pf_y, pf_th

If a mission is running (warehouse), it also records /mission_status:
    route.csv    planned waypoints
    picks.csv    true / estimated position at every stop
    summary.txt  outcome, mission time and pick order

Ground truth is ONLY logged here for evaluation. It is never fed back
into the localization or the navigation.
"""
import csv
import json
import math
import os

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

STATUS_QOS = QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_of(msg):
    p = msg.pose.pose
    return (p.position.x, p.position.y, yaw_from_quat(p.orientation))


class LoggerNode(Node):

    def __init__(self):
        super().__init__('logger_node')
        self.declare_parameter(
            'output_file',
            '~/loc_ws/src/my_localization/results/trajectory_log.csv')
        self.declare_parameter('run_tag', '')   # optional sub-folder
        self.declare_parameter('rate', 10.0)   # Hz

        path = os.path.expanduser(self.get_parameter('output_file').value)
        tag = self.get_parameter('run_tag').value
        if tag:
            path = os.path.join(os.path.dirname(path), tag,
                                os.path.basename(path))
        self.out_dir = os.path.dirname(path)
        os.makedirs(self.out_dir, exist_ok=True)
        self.file = open(path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['t', 'gt_x', 'gt_y', 'gt_th',
                              'dr_x', 'dr_y', 'dr_th',
                              'pf_x', 'pf_y', 'pf_th'])
        self.latest = {'gt': None, 'dr': None, 'pf': None}
        self.t0 = None
        self.rows = 0
        self.picks = None
        self.mission = {}

        self.create_subscription(
            Odometry, 'ground_truth', lambda m: self.store('gt', m), 10)
        self.create_subscription(
            Odometry, 'noisy_odom', lambda m: self.store('dr', m), 10)
        self.create_subscription(
            Odometry, 'pf_pose', lambda m: self.store('pf', m), 10)
        self.create_subscription(
            String, 'mission_status', self.status_cb, STATUS_QOS)
        self.create_timer(1.0 / self.get_parameter('rate').value, self.tick)
        self.get_logger().info(f'Logging to {path}')

    def store(self, key, msg):
        self.latest[key] = pose_of(msg)

    def now(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
        return now - self.t0

    def tick(self):
        if any(v is None for v in self.latest.values()):
            return
        row = [round(self.now(), 3)]
        for key in ('gt', 'dr', 'pf'):
            row += [round(v, 5) for v in self.latest[key]]
        self.writer.writerow(row)
        self.file.flush()
        self.rows += 1

    # ---- mission events -------------------------------------------------
    def status_cb(self, msg):
        ev = json.loads(msg.data)
        kind = ev.get('event')
        if kind == 'route':
            self.mission = {'order': ev['order'],
                            'pose_source': ev.get('pose_source', '')}
            with open(os.path.join(self.out_dir, 'route.csv'), 'w',
                      newline='') as f:
                w = csv.writer(f)
                w.writerow(['x', 'y', 'tag'])
                for x, y, tag in ev['waypoints']:
                    w.writerow([x, y, tag or ''])
        elif kind == 'arrived':
            if self.picks is None:
                self.picks = open(os.path.join(self.out_dir, 'picks.csv'),
                                  'w', newline='')
                csv.writer(self.picks).writerow(
                    ['t', 'name', 'target_x', 'target_y', 'gt_x', 'gt_y',
                     'pf_x', 'pf_y', 'dr_x', 'dr_y'])
            row = [round(self.now(), 3), ev['name'], *ev['target']]
            for key in ('gt', 'pf', 'dr'):
                pose = self.latest[key] or (math.nan, math.nan, 0.0)
                row += [round(pose[0], 4), round(pose[1], 4)]
            csv.writer(self.picks).writerow(row)
            self.picks.flush()
        elif kind in ('complete', 'timeout'):
            with open(os.path.join(self.out_dir, 'summary.txt'), 'w') as f:
                f.write(f'status: {kind}\n')
                f.write(f"mission_time_s: {ev.get('t', 0.0):.1f}\n")
                f.write(f"pick_order: {' '.join(self.mission.get('order', []))}\n")
                f.write(f"pose_source: {self.mission.get('pose_source', '')}\n")

    def close(self):
        self.file.close()
        if self.picks is not None:
            self.picks.close()
        self.get_logger().info(f'Saved {self.rows} rows to {self.out_dir}')


def main(args=None):
    rclpy.init(args=args)
    node = LoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
