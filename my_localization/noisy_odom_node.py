"""Add realistic error to Gazebo's wheel odometry.

Gazebo's diff-drive odometry is almost perfect, so this node models a
real robot's odometry error with the odometry motion model
(Thrun et al., Probabilistic Robotics, ch. 5.4); see motion.py.

Each odometry step is split into (rot1, trans, rot2). Two error types:
  * systematic error: scale factors (e.g. wrong wheel radius or
    wheel separation calibration) -> causes steady drift
  * random error: zero-mean Gaussian noise whose std grows with
    the size of the motion

The corrupted increments are integrated into a dead-reckoning pose,
published on /noisy_odom. The particle filter only ever sees this topic.
"""
import os
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

from my_localization.motion import NoisyOdometry, yaw_from_quat


class NoisyOdomNode(Node):

    def __init__(self):
        super().__init__('noisy_odom_node')
        # Random noise coefficients (std = a * size of motion)
        self.declare_parameter('alpha1', 0.05)  # rot   noise from rot
        self.declare_parameter('alpha2', 0.02)  # rot   noise from trans
        self.declare_parameter('alpha3', 0.05)  # trans noise from trans
        self.declare_parameter('alpha4', 0.01)  # trans noise from rot
        # Systematic calibration error
        self.declare_parameter('trans_scale', 1.02)  # +2 % distance
        self.declare_parameter('rot_scale', 1.04)    # +4 % rotation
        self.declare_parameter('seed', int(os.environ.get('AUDIT_SEED') or 42))

        p = self.get_parameter
        self.model = NoisyOdometry(
            alphas=(p('alpha1').value, p('alpha2').value,
                    p('alpha3').value, p('alpha4').value),
            trans_scale=p('trans_scale').value,
            rot_scale=p('rot_scale').value,
            seed=p('seed').value)

        self.sub = self.create_subscription(Odometry, 'odom', self.cb, 50)
        self.pub = self.create_publisher(Odometry, 'noisy_odom', 50)

    def cb(self, msg):
        clean = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                 yaw_from_quat(msg.pose.pose.orientation))
        x, y, th = self.model.step(clean)
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'odom'
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
        out.pose.pose.orientation.z = math.sin(th / 2.0)
        out.pose.pose.orientation.w = math.cos(th / 2.0)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = NoisyOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
