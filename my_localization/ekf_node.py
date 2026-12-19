"""EKF localization node: odometry + IMU gyro + fiducial markers.

Inputs (the ONLY data used to estimate the pose):
  /noisy_odom    nav_msgs/Odometry          distance driven
  /imu           sensor_msgs/Imu            yaw rate (gyro, with bias)
  /landmark_obs  std_msgs/Float64MultiArray [id, range, bearing, ...]
plus the known map of landmark positions. Ground truth is never used.

Output:
  /ekf_pose      nav_msgs/Odometry          pose estimate and covariance

Parameter ``use_imu:=false`` takes the heading from odometry instead,
which is the comparison case. The filter itself is in ekf_core.py.
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray

from my_localization.ekf_core import EKF
from my_localization.motion import odom_increment, yaw_from_quat
from my_localization.particle_filter_node import load_landmarks


class EkfNode(Node):

    def __init__(self):
        super().__init__('ekf_node')
        self.declare_parameter('landmark_map', 'assignment')
        self.declare_parameter('init_pose', [0.0, 0.0, 0.0])
        self.declare_parameter('use_imu', True)
        self.declare_parameter('range_std', 0.12)             # m
        self.declare_parameter('bearing_std', 0.06)           # rad
        self.declare_parameter('trans_std', 0.08)             # of distance
        self.declare_parameter('gyro_std', 0.005)             # rad/s
        self.declare_parameter('bias_walk', 2e-5)             # rad/s/sqrt(s)
        self.declare_parameter('latency', 0.15)               # s, marker delay

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        landmarks = load_landmarks(p('landmark_map'))
        self.use_imu = p('use_imu')
        self.latency = p('latency')
        self.ekf = EKF(landmarks, init_pose=p('init_pose'),
                       trans_std=p('trans_std'), gyro_std=p('gyro_std'),
                       bias_walk=p('bias_walk'), range_std=p('range_std'),
                       bearing_std=p('bearing_std'),
                       estimate_bias=self.use_imu)
        self.prev_odom = None
        self.last_imu = None
        self.last_odom_t = None
        self.speed = 0.0
        self.turn = 0.0
        self.still = True
        self.last_log = 0.0

        self.create_subscription(Odometry, 'noisy_odom', self.odom_cb, 50)
        self.create_subscription(Imu, 'imu', self.imu_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(
            Float64MultiArray, 'landmark_obs', self.obs_cb, 10)
        self.pub = self.create_publisher(Odometry, 'ekf_pose', 10)
        self.get_logger().info(
            f'EKF started ({len(landmarks)} landmarks, '
            f'{"gyro" if self.use_imu else "odometry"} heading)')

    def odom_cb(self, msg):
        pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                yaw_from_quat(msg.pose.pose.orientation))
        if self.prev_odom is not None:
            rot1, trans, rot2 = odom_increment(self.prev_odom, pose)
            self.still = abs(trans) < 2e-4 and abs(rot1 + rot2) < 2e-4
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if self.last_odom_t is not None and t > self.last_odom_t:
                dt = t - self.last_odom_t
                self.speed = abs(trans) / dt
                if not self.use_imu:
                    self.turn = abs(rot1 + rot2) / dt
            self.last_odom_t = t
            if self.use_imu:
                self.ekf.predict_translation(trans)
            else:
                for rot, first in ((rot1, True), (rot2, False)):
                    self.ekf.predict_heading(
                        rot, 0.1 * abs(rot) + 0.05 * abs(trans))
                    if first:
                        self.ekf.predict_translation(trans)
        self.prev_odom = pose
        self.publish(msg.header.stamp)

    def imu_cb(self, msg):
        if not self.use_imu:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_imu is not None:
            dt = t - self.last_imu
            if 0.0 < dt < 0.2:
                omega = msg.angular_velocity.z
                self.ekf.predict_gyro(omega, dt, self.still)
                self.turn = abs(omega - self.ekf.x[3])
        self.last_imu = t

    def obs_cb(self, msg):
        d = msg.data
        self.ekf.update([(d[i], d[i + 1], d[i + 2])
                         for i in range(0, len(d), 3)],
                        self.speed, self.turn, self.latency)

    def publish(self, stamp):
        x, y, th, bias, cov = self.ekf.estimate()
        out = Odometry()
        out.header.stamp = stamp
        out.header.frame_id = 'world'
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
        out.pose.pose.orientation.z = math.sin(th / 2.0)
        out.pose.pose.orientation.w = math.cos(th / 2.0)
        c = [0.0] * 36
        c[0], c[1], c[5] = cov[0, 0], cov[0, 1], cov[2, 2]
        c[6], c[7] = cov[1, 0], cov[1, 1]
        out.pose.covariance = c
        self.pub.publish(out)
        now = stamp.sec + stamp.nanosec * 1e-9
        if now - self.last_log > 30.0:
            self.last_log = now
            self.get_logger().info(
                f'gyro bias estimate {bias * 1000:.2f} mrad/s, '
                f'{self.ekf.accepted} markers fused, '
                f'{self.ekf.rejected} rejected, '
                f'{self.ekf.recoveries} recoveries')


def main(args=None):
    rclpy.init(args=args)
    node = EkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
