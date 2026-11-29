"""Check that the mobile manipulator drives, moves its arm and streams sensors.

Run with the manipulator world already running (manipulator.launch.py):

    ros2 run my_localization manipulator_selftest_node

Steps: drive forward, turn in place, command every arm and gripper joint to a
target and compare with /joint_states, then report the rate and a content
check for the end-effector camera, front RGB-D camera, LiDAR and IMU.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Float64

from my_localization.motion import wrap, yaw_from_quat

# joint -> (command topic, target, tolerance)
ARM_TARGETS = {
    'lift_joint': ('lift_cmd', 0.40, 0.05),
    'arm_yaw_joint': ('arm_yaw_cmd', 0.80, 0.10),
    'shoulder_joint': ('shoulder_cmd', -0.30, 0.10),
    'elbow_joint': ('elbow_cmd', 0.60, 0.10),
    'wrist_joint': ('wrist_cmd', -0.30, 0.12),
    'finger_l_joint': ('finger_l_cmd', 0.02, 0.012),
    'finger_r_joint': ('finger_r_cmd', 0.02, 0.012),
}
# (name, v, w, seconds, expected travel m, expected yaw change rad)
DRIVE = [('drive forward', 0.30, 0.0, 4.0, 1.2, 0.0),
         ('turn in place', 0.0, 0.5, 3.0, 0.0, 1.5)]
ARM_TIME = 6.0
REST = 1.0
TOL = 0.35


def judge_drive(travel, dyaw, exp_travel, exp_dyaw):
    """Return (ok, message) for a base manoeuvre."""
    moved = travel > 0.05 or abs(dyaw) > 0.1
    if not moved:
        return False, 'robot did not move'
    ok_t = abs(travel - exp_travel) <= max(0.1, TOL * exp_travel)
    ok_y = abs(dyaw - exp_dyaw) <= max(0.15, TOL * abs(exp_dyaw))
    return ok_t and ok_y, (f'travel {travel:.2f} m (expect {exp_travel:.2f}), '
                           f'yaw {dyaw:+.2f} rad (expect {exp_dyaw:+.2f})')


def judge_joint(actual, target, tol):
    return abs(actual - target) <= tol


def image_stats(msg):
    """(mean, std) of the finite pixel values of an Image message."""
    data = bytes(msg.data)
    if msg.encoding in ('32FC1',):
        arr = np.frombuffer(data, dtype=np.float32)
    elif msg.encoding in ('16UC1', 'mono16'):
        arr = np.frombuffer(data, dtype=np.uint16).astype(np.float32)
    else:
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


class ManipulatorSelfTest(Node):
    def __init__(self):
        super().__init__('manipulator_selftest')
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.arm_pub = {j: self.create_publisher(Float64, t, 10)
                        for j, (t, _, _) in ARM_TARGETS.items()}
        self.create_subscription(Odometry, 'ground_truth', self.on_gt, 10)
        self.create_subscription(JointState, 'joint_states', self.on_js, 10)
        self.counts = {'ee_camera/image': 0, 'front_rgbd/image': 0,
                       'front_rgbd/depth_image': 0, 'scan': 0, 'imu': 0}
        self.last_img = {}
        for topic, typ in (('ee_camera/image', Image),
                           ('front_rgbd/image', Image),
                           ('front_rgbd/depth_image', Image),
                           ('scan', LaserScan), ('imu', Imu)):
            self.create_subscription(
                typ, topic, lambda m, t=topic: self.on_sensor(t, m),
                qos_profile_sensor_data)
        self.pose = None
        self.joints = {}
        self.stage = 0           # 0..len(DRIVE)-1 drive, then arm, then done
        self.stage_start = None
        self.start_pose = None
        self.t_first = None
        self.results = []
        self.create_timer(0.1, self.tick)
        self.get_logger().info('Waiting for /ground_truth and /joint_states')

    def on_gt(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_js(self, msg):
        self.joints = dict(zip(msg.name, msg.position))

    def on_sensor(self, topic, msg):
        self.counts[topic] += 1
        if topic.endswith('image'):
            self.last_img[topic] = msg

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def drive(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def tick(self):
        if self.pose is None:
            return
        t = self.now()
        if self.stage_start is None:
            self.stage_start, self.t_first = t, t
            self.start_pose = self.pose
            self.announce()
        el = t - self.stage_start
        n = len(DRIVE)
        if self.stage < n:
            _, v, w, dur, e_t, e_y = DRIVE[self.stage]
            self.drive(v, w) if el < dur else self.drive(0.0, 0.0)
            if el >= dur + REST:
                self.finish_drive()
                self.next_stage(t)
        elif self.stage == n:
            for j, (_, target, _) in ARM_TARGETS.items():
                m = Float64()
                m.data = float(target)
                self.arm_pub[j].publish(m)
            if el >= ARM_TIME:
                self.finish_arm()
                self.next_stage(t)
        else:
            self.report(t)

    def announce(self):
        n = len(DRIVE)
        name = DRIVE[self.stage][0] if self.stage < n else 'arm and gripper'
        self.get_logger().info(f'Stage {self.stage + 1}: {name}')

    def next_stage(self, t):
        self.stage += 1
        self.stage_start = t
        self.start_pose = self.pose
        if self.stage <= len(DRIVE):
            self.announce()

    def finish_drive(self):
        name, _, _, _, e_t, e_y = DRIVE[self.stage]
        x0, y0, a0 = self.start_pose
        x1, y1, a1 = self.pose
        ok, msg = judge_drive(math.hypot(x1 - x0, y1 - y0), wrap(a1 - a0),
                              e_t, e_y)
        self.results.append((name, ok, msg))

    def finish_arm(self):
        if not self.joints:
            self.results.append(('arm and gripper', False,
                                 'no /joint_states received'))
            return
        for j, (_, target, tol) in ARM_TARGETS.items():
            if j not in self.joints:
                self.results.append((j, False, 'joint missing in /joint_states'))
                continue
            a = self.joints[j]
            self.results.append(
                (j, judge_joint(a, target, tol),
                 f'at {a:+.3f} (target {target:+.3f}, tol {tol})'))

    def report(self, t):
        dur = max(t - self.t_first, 1e-3)
        print('\n=== Mobile manipulator self-test ===')
        for name, ok, msg in self.results:
            print(f'{"PASS" if ok else "FAIL"}  {name:<16} {msg}')
        print('--- sensors (messages received over the whole test) ---')
        for topic, c in self.counts.items():
            line = f'{"PASS" if c > 0 else "FAIL"}  {topic:<24} {c:4d} msgs ({c / dur:.1f} Hz)'
            img = self.last_img.get(topic)
            if img is not None:
                mean, std = image_stats(img)
                flat = ' (IMAGE LOOKS EMPTY)' if std < 1e-3 else ''
                line += (f'  {img.width}x{img.height} {img.encoding} '
                         f'mean {mean:.1f} std {std:.1f}{flat}')
            print(line)
        bad = [n for n, ok, _ in self.results if not ok]
        none = [k for k, c in self.counts.items() if c == 0]
        if not bad and not none:
            print('ALL PASSED: base drives, arm moves, sensors stream.')
        if any(m == 'robot did not move' for _, _, m in self.results):
            print('Base did not move. Check:\n'
                  '  gz topic -l | grep -E "cmd_vel|odom"\n'
                  '  gz topic -e -t /cmd_vel -n 1\n'
                  '  gz topic -e -t /odom -n 1   (no output = DiffDrive not loaded)')
        if none:
            print('No sensor data on: ' + ', '.join(none) + '\n'
                  'If Gazebo printed ogre2 / OpenGL errors, regenerate with\n'
                  '  python3 scripts/generate_manipulator_world.py --render ogre')
        raise SystemExit(0)


def main(args=None):
    rclpy.init(args=args)
    node = ManipulatorSelfTest()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
