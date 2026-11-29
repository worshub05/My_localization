"""Particle filter (Monte Carlo) localization node.

Inputs (the ONLY data used to estimate the pose):
  /noisy_odom    nav_msgs/Odometry          noisy dead-reckoning pose
  /landmark_obs  std_msgs/Float64MultiArray [id, range, bearing, ...]
plus the known map of landmark positions.
Ground truth is never used here.

Output:
  /pf_pose       nav_msgs/Odometry          weighted-mean pose estimate

The algorithm itself lives in pf_core.py (ROS-independent).
Parameter ``landmark_map`` selects the map: 'assignment' (the original
8-pillar world) or 'warehouse' (fiducial markers in the warehouse).
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from my_localization.motion import is_still, odom_increment, yaw_from_quat
from my_localization.pf_core import ParticleFilter

# Original assignment world: landmark (x, y), matching landmark_world.sdf
ASSIGNMENT_LANDMARKS = [(-2.0, -2.0), (3.0, -2.5), (8.0, -2.0), (8.0, 2.0),
                        (8.0, 6.0), (3.0, 6.5), (-2.0, 6.0), (-2.0, 2.0)]


def load_landmarks(name):
    if name == 'assignment':
        return ASSIGNMENT_LANDMARKS
    if name == 'warehouse':
        from my_localization.warehouse import MARKERS
        return MARKERS
    raise ValueError(f'Unknown landmark_map: {name}')


class ParticleFilterNode(Node):

    def __init__(self):
        super().__init__('particle_filter_node')
        self.declare_parameter('landmark_map', 'assignment')
        self.declare_parameter('num_particles', 500)
        self.declare_parameter('init_pose', [0.0, 0.0, 0.0])
        self.declare_parameter('init_std', [0.1, 0.05])       # m, rad
        # Filter motion noise: larger than the true random noise so the
        # particles also cover the unknown systematic odometry error.
        self.declare_parameter('alphas', [0.1, 0.05, 0.1, 0.05])
        # Filter sensor noise: slightly larger than the true sensor noise
        self.declare_parameter('range_std', 0.2)               # m
        self.declare_parameter('bearing_std', 0.1)             # rad
        self.declare_parameter('jitter', [0.01, 0.005])        # m, rad
        self.declare_parameter('seed', 0)

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        landmarks = load_landmarks(p('landmark_map'))
        self.pf = ParticleFilter(
            landmarks, n=p('num_particles'), init_pose=p('init_pose'),
            init_std=p('init_std'), alphas=p('alphas'),
            range_std=p('range_std'), bearing_std=p('bearing_std'),
            jitter=p('jitter'), seed=p('seed'))
        self.prev_odom = None

        self.create_subscription(Odometry, 'noisy_odom', self.odom_cb, 50)
        self.create_subscription(
            Float64MultiArray, 'landmark_obs', self.obs_cb, 10)
        self.pub = self.create_publisher(Odometry, 'pf_pose', 10)
        self.get_logger().info(
            f'Particle filter started with {p("num_particles")} particles '
            f'and {len(landmarks)} landmarks ({p("landmark_map")} map)')

    def odom_cb(self, msg):
        pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                yaw_from_quat(msg.pose.pose.orientation))
        if self.prev_odom is not None:
            inc = odom_increment(self.prev_odom, pose)
            if not is_still(*inc):
                self.pf.predict(*inc)
        self.prev_odom = pose
        self.publish(msg.header.stamp)

    def obs_cb(self, msg):
        d = msg.data
        obs = [(d[i], d[i + 1], d[i + 2]) for i in range(0, len(d), 3)]
        self.pf.update(obs)

    def publish(self, stamp):
        x, y, th, cov = self.pf.estimate()
        out = Odometry()
        out.header.stamp = stamp
        out.header.frame_id = 'world'
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x = float(x)
        out.pose.pose.position.y = float(y)
        out.pose.pose.orientation.z = math.sin(th / 2.0)
        out.pose.pose.orientation.w = math.cos(th / 2.0)
        c = [0.0] * 36
        c[0], c[1], c[6], c[7] = cov[0, 0], cov[0, 1], cov[1, 0], cov[1, 1]
        out.pose.covariance = [float(v) for v in c]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ParticleFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
