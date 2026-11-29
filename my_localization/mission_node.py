"""Warehouse order-picking mission: plan a route and drive it.

1. Plans the shortest route dock -> picks -> packing station -> dock over
   the aisle graph (exact pick ordering for up to 7 picks).
2. Drives it closed-loop with a path follower, using the robot's
   *estimated* pose: /pf_pose (particle filter, default) or /noisy_odom
   (odometry only, for comparison). Ground truth is never used.
3. Stops and dwells at every pick, then publishes mission events as JSON
   on /mission_status (route, arrived, complete, timeout) for the logger.

The node exits when the mission ends, which shuts down the launch file.
"""
import json
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from my_localization.controller import PathFollower
from my_localization.motion import yaw_from_quat
from my_localization.warehouse import NODES, node_of, plan_mission

STATUS_QOS = QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class MissionNode(Node):

    def __init__(self):
        super().__init__('mission_node')
        self.declare_parameter('orders', 'R0-S2,R1-S3,R2-S1,R2-N4')
        self.declare_parameter('optimize_order', True)
        self.declare_parameter('pose_source', 'pf')      # 'pf' or 'odom'
        self.declare_parameter('start_delay', 3.0)       # s
        self.declare_parameter('dwell', 2.0)             # s at each stop
        self.declare_parameter('v_max', 0.4)             # m/s
        self.declare_parameter('w_max', 0.8)             # rad/s
        self.declare_parameter('rate', 20.0)             # Hz
        self.declare_parameter('timeout', 450.0)         # s

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        orders = [o.strip() for o in p('orders').split(',') if o.strip()]
        self.seq, self.waypoints = plan_mission(orders, p('optimize_order'))
        self.follower = PathFollower(self.waypoints, v_max=p('v_max'),
                                     w_max=p('w_max'), dwell=p('dwell'))
        source = p('pose_source')
        topic = {'pf': 'pf_pose', 'odom': 'noisy_odom'}.get(source)
        if topic is None:
            raise ValueError("pose_source must be 'pf' or 'odom'")
        self.start_delay = p('start_delay')
        self.timeout = p('timeout')

        self.pose = None
        self.t_start = None
        self.finished_at = None
        self.create_subscription(Odometry, topic, self.pose_cb, 20)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.status_pub = self.create_publisher(
            String, 'mission_status', STATUS_QOS)
        self.create_timer(1.0 / p('rate'), self.tick)

        length = sum(math.dist(a[:2], b[:2])
                     for a, b in zip(self.waypoints, self.waypoints[1:]))
        self.get_logger().info(
            f'Pick order: {" -> ".join(self.seq)} | route {length:.1f} m | '
            f'navigating on /{topic}')
        self.send({'event': 'route', 'pose_source': source,
                   'order': self.seq,
                   'waypoints': [[x, y, tag] for x, y, tag in self.waypoints]})

    def send(self, payload):
        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)

    def pose_cb(self, msg):
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     yaw_from_quat(msg.pose.pose.orientation))

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        cmd = Twist()
        if now == 0.0 or self.pose is None:        # no clock or pose yet
            self.cmd_pub.publish(cmd)
            return
        if self.t_start is None:
            self.t_start = now
        t = now - self.t_start

        if self.finished_at is not None:
            self.cmd_pub.publish(cmd)
            if t > self.finished_at + 2.0:
                raise SystemExit
            return
        if t < self.start_delay:
            self.cmd_pub.publish(cmd)
            return
        if t > self.timeout:
            self.get_logger().warn('Mission timed out')
            self.send({'event': 'timeout', 't': t})
            self.finished_at = t
            self.cmd_pub.publish(cmd)
            return

        v, w, events = self.follower.command(self.pose, t)
        for kind, tag in events:
            if kind == 'arrived':
                tx, ty = NODES[node_of(tag)]
                self.get_logger().info(f'Arrived at {tag}')
                self.send({'event': 'arrived', 'name': tag,
                           'target': [tx, ty], 't': t})
            elif kind == 'complete':
                self.get_logger().info(f'Mission complete in {t:.1f} s')
                self.send({'event': 'complete', 't': t})
                self.finished_at = t
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())          # leave the robot stopped
        except Exception:  # noqa: BLE001  (context may already be shut down)
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
