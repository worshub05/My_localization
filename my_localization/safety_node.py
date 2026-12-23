"""Obstacle stop: /cmd_vel_raw + /scan -> /cmd_vel.

The mission publishes what it wants on /cmd_vel_raw; only this node talks to
the wheels. Without a recent scan the robot is not allowed to drive forward.
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan

from my_localization.obstacle import SpeedLimiter, gap_ahead


class SafetyNode(Node):

    def __init__(self):
        super().__init__('safety_node')
        self.declare_parameter('stop_gap', 0.30)
        self.declare_parameter('slow_gap', 0.80)
        self.limiter = SpeedLimiter(self.get_parameter('stop_gap').value,
                                    self.get_parameter('slow_gap').value)
        self.gap = math.inf
        self.scan_time = None
        self.stopped_at = None
        self.stops = 0
        self.touched = {}
        self.create_subscription(Contacts, 'arm_contacts', self.touch_cb, 10)
        self.create_subscription(LaserScan, 'scan', self.scan_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel_raw', self.cmd_cb, 10)
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def scan_cb(self, msg):
        self.gap = gap_ahead(msg.ranges, msg.angle_min, msg.angle_increment,
                             msg.range_min)
        self.scan_time = self.now()

    def touch_cb(self, msg):
        now = self.now()
        for c in msg.contacts:
            pair = (c.collision1.name, c.collision2.name)
            if any('::finger_' in n for n in pair) and any(
                    n.startswith('parcel::') for n in pair):
                continue                  # that is the gripper holding it
            if now - self.touched.get(pair, -1e9) > 2.0:
                self.get_logger().error(f'ARM CONTACT: {pair[0]} <> {pair[1]}')
            self.touched[pair] = now

    def cmd_cb(self, msg):
        now = self.now()
        fresh = self.scan_time is not None and now - self.scan_time < 0.5
        out = Twist()
        out.angular.z = msg.angular.z
        out.linear.x = float(self.limiter.limit(msg.linear.x,
                                                self.gap if fresh else 0.0))
        self.pub.publish(out)
        self.report(now, fresh, msg.linear.x)

    def report(self, now, fresh, wanted):
        blocked = fresh and self.limiter.blocked and wanted > 0.0
        if blocked and self.stopped_at is None:
            self.stopped_at = now
            self.stops += 1
            self.get_logger().warn(
                f'OBSTACLE {self.gap:.2f} m ahead: stop {self.stops}')
        elif self.stopped_at is not None and not self.limiter.blocked:
            self.get_logger().info(
                f'Path clear: resumed after {now - self.stopped_at:.1f} s')
            self.stopped_at = None


def main(args=None):
    rclpy.init(args=args)
    node = SafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
