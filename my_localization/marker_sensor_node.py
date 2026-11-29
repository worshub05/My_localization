"""Simulated fiducial-marker camera for the warehouse.

Models a forward-facing camera that detects AprilTag-style markers on
racks and walls. A marker is reported only if it is within range, inside
the field of view, facing the camera at a readable angle and not hidden
behind a rack (line of sight). Each detection carries the marker's ID,
range (m) and bearing (rad), with Gaussian noise added.

The simulator's true pose is used here only to *generate* the simulated
measurement (it plays the role of the real world). The particle filter
never receives the true pose, only these noisy readings.

Published on /landmark_obs as a flat Float64MultiArray:
    [id0, r0, b0, id1, r1, b1, ...]
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from my_localization.motion import wrap, yaw_from_quat
from my_localization.warehouse import visible_markers


class MarkerSensorNode(Node):

    def __init__(self):
        super().__init__('marker_sensor_node')
        self.declare_parameter('rate', 5.0)                  # Hz
        self.declare_parameter('max_range', 6.0)             # m
        self.declare_parameter('fov_deg', 120.0)
        self.declare_parameter('max_incidence_deg', 75.0)
        self.declare_parameter('range_std', 0.10)            # m
        self.declare_parameter('bearing_std', 0.05)          # rad (~3 deg)
        self.declare_parameter('seed', 7)

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.max_range = p('max_range')
        self.fov = math.radians(p('fov_deg'))
        self.max_incidence = math.radians(p('max_incidence_deg'))
        self.range_std = p('range_std')
        self.bearing_std = p('bearing_std')
        self.rng = np.random.default_rng(p('seed'))

        self.true_pose = None
        self.create_subscription(Odometry, 'ground_truth', self.gt_cb, 10)
        self.pub = self.create_publisher(Float64MultiArray, 'landmark_obs', 10)
        self.create_timer(1.0 / p('rate'), self.tick)

    def gt_cb(self, msg):
        self.true_pose = (msg.pose.pose.position.x,
                          msg.pose.pose.position.y,
                          yaw_from_quat(msg.pose.pose.orientation))

    def tick(self):
        if self.true_pose is None:
            return
        data = []
        for i, r, b in visible_markers(self.true_pose, self.max_range,
                                       self.fov, self.max_incidence):
            data += [float(i),
                     r + self.rng.normal(0.0, self.range_std),
                     wrap(b + self.rng.normal(0.0, self.bearing_std))]
        msg = Float64MultiArray()
        msg.data = data
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MarkerSensorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
