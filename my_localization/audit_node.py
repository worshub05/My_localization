"""Shelf-audit mission for the mobile manipulator.

1. Plans a tour of the aisle stops that give access to the chosen shelf
   slots (exact/nearest-neighbour ordering over the aisle graph).
2. Drives it with the path follower on the *estimated* pose (/pf_pose or
   /noisy_odom). Ground truth is only logged, never used for control.
3. At each stop it scans: for every slot and shelf level it solves the arm
   inverse kinematics so the end-effector camera looks straight at the
   label from `standoff` m, waits for the arm to settle, corrects the sag
   once from /joint_states, and decodes the QR code.
4. Compares what it read with the expected stock and writes a report.

Parameters: slots ('quick', 'all' or a comma list such as R0-N2,R1-S3),
pose_source ('pf' or 'odom'), standoff, out_dir, timeout.
"""
import csv
import json
import math
import os

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String

from my_localization import inventory as inv
from my_localization import manipulator as mp
from my_localization import warehouse as wh
from my_localization.controller import PathFollower
from my_localization.delivery import Delivery
from my_localization.motion import yaw_from_quat
from my_localization.shelf_scanner import decode_label, image_from_msg

STATUS_QOS = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
JOINT_TOPICS = {'lift_joint': 'lift_cmd', 'arm_yaw_joint': 'arm_yaw_cmd',
                'shoulder_joint': 'shoulder_cmd', 'elbow_joint': 'elbow_cmd',
                'wrist_joint': 'wrist_cmd'}


def plan_tour(stop_nodes, start='DOCK', end='DOCK'):
    """Waypoints [(x, y, tag)] visiting every stop node, then returning."""
    order = wh.order_picks(list(stop_nodes), start, end, end)
    wps = [(*wh.NODES[wh.node_of(start)], None)]
    here = start
    for stop in list(order) + [end]:
        path = wh.shortest_path(here, stop)
        nodes = path[1:] or path[:1]
        for i, n in enumerate(nodes):
            wps.append((*wh.NODES[n], stop if i == len(nodes) - 1 else None))
        here = stop
    return order, wh._drop_collinear(wps)


class AuditNode(Node):

    def __init__(self):
        super().__init__('audit_node')
        self.declare_parameter('slots', 'quick')
        self.declare_parameter('pose_source', 'pf')
        self.declare_parameter('standoff', 0.35)
        self.declare_parameter('deliver', False)
        self.declare_parameter('start_delay', 3.0)
        self.declare_parameter('v_max', 0.4)
        self.declare_parameter('w_max', 0.8)
        self.declare_parameter('rate', 20.0)
        self.declare_parameter('look_time', 3.0)
        self.declare_parameter('timeout', 1800.0)
        self.declare_parameter(
            'out_dir', '~/loc_ws/src/my_localization/results/audit')
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        spec = p('slots')
        if spec == 'quick':
            slots = list(inv.QUICK_SLOTS)
        elif spec == 'all':
            slots = inv.all_slots()
        else:
            slots = [s.strip() for s in spec.split(',') if s.strip()]
        self.stops = inv.group_by_stop(slots)
        self.order, self.waypoints = plan_tour(self.stops)
        self.follower = PathFollower(self.waypoints, v_max=p('v_max'),
                                     w_max=p('w_max'), dwell=0.0)
        topic = {'pf': 'pf_pose', 'ekf': 'ekf_pose',
                 'odom': 'noisy_odom'}[p('pose_source')]
        self.pose_source = p('pose_source')
        self.standoff = p('standoff')
        self.start_delay = p('start_delay')
        self.look_time = p('look_time')
        self.timeout = p('timeout')
        self.out_dir = os.path.expanduser(p('out_dir'))

        self.pose = None
        self.truth = None
        self.joints = {}
        self.img = None
        self.img_seq = 0
        self.t0 = None
        self.state = 'START'
        self.cmd_q = dict(mp.STOW)
        self.cmd_time = 0.0
        self.q_ref, self.q_ref_time = {}, 0.0
        self.queue = []
        self.item = None
        self.item_state = None
        self.item_t = 0.0
        self.last_decode_seq = -1
        self.reads = {}
        self.stop_log = []
        self.frames = {}
        self.failed = {}
        self.turned_item = None
        self.turn_goal = 0.0
        self.turn_t = 0.0
        self.stowed = False
        self.retried = set()
        self.force_turn = set()
        self.finished_at = None
        self.arm_errors = []        # joint error at each look
        self.second_moves = 0
        self.deliver = p('deliver')
        self.delivery_steps = None
        self.audit_time = None
        self.delivery = Delivery(self)

        self.create_subscription(Odometry, topic, self.on_pose, 20)
        self.create_subscription(Odometry, 'ground_truth', self.on_truth, 20)
        self.create_subscription(JointState, 'joint_states', self.on_js, 20)
        self.create_subscription(Image, 'ee_camera/image', self.on_img,
                                 qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.arm_pub = {j: self.create_publisher(Float64, t, 10)
                        for j, t in JOINT_TOPICS.items()}
        self.status_pub = self.create_publisher(String, 'audit_status',
                                                STATUS_QOS)
        self.create_timer(1.0 / p('rate'), self.tick)

        length = sum(math.dist(a[:2], b[:2])
                     for a, b in zip(self.waypoints, self.waypoints[1:]))
        self.get_logger().info(
            f'Audit of {len(slots)} slots at {len(self.stops)} stops, '
            f'route {length:.1f} m, navigating on /{topic}')
        self.send({'event': 'route', 'slots': slots, 'stops': self.order,
                   'length_m': length})

    # --- plumbing ---------------------------------------------------------
    def send(self, payload):
        m = String()
        m.data = json.dumps(payload)
        self.status_pub.publish(m)

    def on_pose(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_truth(self, msg):
        p = msg.pose.pose
        self.truth = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_js(self, msg):
        self.joints = dict(zip(msg.name, msg.position))

    def on_img(self, msg):
        self.img = msg
        self.img_seq += 1

    def drive(self, v=0.0, w=0.0):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def command_arm(self, q, now):
        if q is not self.cmd_q:
            self.cmd_q = q
            self.cmd_time = now
        for j, topic_val in q.items():
            m = Float64()
            m.data = float(topic_val)
            self.arm_pub[j].publish(m)

    def settled(self, now):
        """Arm has stopped moving after the last command."""
        q = {j: self.joints.get(j, 0.0) for j in JOINT_TOPICS}
        if any(abs(q[j] - self.q_ref.get(j, 1e9)) > 0.004 for j in q):
            self.q_ref, self.q_ref_time = q, now
        waited = now - self.cmd_time
        # on target and still: no need to wait any longer
        if (self.arm_error(self.cmd_q) < 0.01 and waited > 0.3
                and now - self.q_ref_time > 0.25):
            return True
        return (waited > 1.0 and now - self.q_ref_time > 0.6) or waited > 9.0

    def arm_error(self, target):
        """Largest joint error (rad, or m for the lift) against target."""
        return max(abs(target[j] - self.joints.get(j, 0.0))
                   for j in JOINT_TOPICS if j in target)

    def start_look(self, q, now):
        self.q_cmd2 = q
        self.item_state = 'LOOK'
        self.item_t = now
        self.last_decode_seq = self.img_seq
        self.arm_errors.append(self.arm_error(self.q_target))

    # --- main loop --------------------------------------------------------
    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now == 0.0 or self.pose is None or not self.joints:
            self.drive()
            return
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        if self.finished_at is not None:
            self.drive()
            if t > self.finished_at + 2.0:
                raise SystemExit
            return
        if t > self.timeout:
            self.get_logger().warn('Audit timed out')
            self.finish(t, completed=False)
            return

        if self.state == 'START':
            self.drive()
            self.command_arm(mp.STOW, now)
            if t > self.start_delay and self.settled(now):
                self.state = 'SPAWN' if self.deliver else 'NAV'
                self.spawn_steps = self.delivery.spawn()
        elif self.state == 'SPAWN':
            self.drive()
            if next(self.spawn_steps, 'done') == 'done':
                self.state = 'NAV'
        elif self.state == 'NAV':
            self.command_arm(mp.STOW, now)
            v, w, events = self.follower.command(self.pose, t)
            self.drive(v, w)
            for kind, tag in events:
                if kind == 'arrived' and tag in self.stops:
                    self.begin_stop(tag, t)
                elif kind == 'complete' and self.deliver:
                    self.audit_time = t
                    self.delivery_steps = self.delivery.run()
                    self.state = 'DELIVER'
                elif kind == 'complete':
                    self.finish(t, completed=True)
        elif self.state == 'DELIVER':
            if next(self.delivery_steps, 'done') == 'done':
                self.finish(t, completed=True)
        elif self.state == 'SCAN':
            self.drive()
            self.scan_step(now, t)
        elif self.state == 'STOW':
            self.drive()
            self.command_arm(mp.STOW, now)
            if self.settled(now):
                self.state = 'NAV'

    # --- scanning ---------------------------------------------------------
    def begin_stop(self, node, t):
        self.get_logger().info(f'Arrived at {node}: scanning '
                               f'{", ".join(self.stops[node])}')
        err = None
        if self.truth is not None:
            err = math.dist(self.pose[:2], self.truth[:2])
        self.stop_log.append({'stop': node, 't': t, 'pose_error_m': err})
        self.queue = [(s, lv) for s in self.stops[node]
                      for lv in range(len(inv.LEVEL_Z))]
        self.item = None
        self.state = 'SCAN'

    def scan_step(self, now, t):
        if self.item is None:
            if not self.queue:
                self.state = 'STOW'
                self.command_arm(mp.STOW, now)
                return
            self.item = self.queue.pop(0)
            slot, lv = self.item
            pos, _ = inv.label_pose(slot, lv)
            self.q_target = mp.aim_camera(self.pose, pos, self.standoff)
            if ((self.q_target is None or self.item in self.force_turn)
                    and self.turned_item != self.item):
                # out of arm reach or unreadable from here: stow, turn to
                # face the rack square-on (gives the arm more reach)
                self.turn_goal = math.atan2(pos[1] - self.pose[1],
                                            pos[0] - self.pose[0])
                self.turn_t = now
                self.stowed = False
                self.item_state = 'TURN'
                self.command_arm(mp.STOW, now)
                return
            if self.q_target is None:
                tp = None if self.truth is None else [round(v, 2) for v in self.truth]
                self.get_logger().info(
                    f'{slot}-L{lv + 1} unreachable: est pose '
                    f'{[round(v, 2) for v in self.pose]}, true pose {tp}, '
                    f'target {[round(v, 2) for v in pos]}')
                self.record(slot, lv, None, now, note='unreachable')
                self.item = None
                return
            self.item_state = 'AIM'
            self.command_arm(self.q_target, now)
            return
        slot, lv = self.item
        if self.item_state == 'TURN':
            self.command_arm(mp.STOW, now)
            err = math.atan2(math.sin(self.turn_goal - self.pose[2]),
                             math.cos(self.turn_goal - self.pose[2]))
            if not self.stowed:
                self.stowed = self.settled(now)
                return
            if abs(err) > 0.06 and now - self.turn_t < 25.0:
                w = max(-0.6, min(0.6, 2.0 * err))
                if abs(w) < 0.15:
                    w = math.copysign(0.15, err)
                self.drive(0.0, w)
                return
            self.drive()
            self.turned_item = self.item
            self.queue.insert(0, self.item)
            self.item = None
            return
        if self.item_state == 'AIM':
            self.command_arm(self.q_target, now)
            if self.settled(now):
                if self.arm_error(self.q_target) < 0.01:
                    self.start_look(self.q_target, now)
                    return
                self.second_moves += 1
                # one correction for gravity sag measured in /joint_states
                fix = {j: min(max(self.q_target[j] + 1.0 * (
                    self.q_target[j] - self.joints.get(j, 0.0)),
                    mp.LIMITS[j][0]), mp.LIMITS[j][1])
                    for j in self.q_target}
                self.q_cmd2 = fix
                self.item_state = 'AIM2'
                self.command_arm(fix, now)
        elif self.item_state == 'AIM2':
            self.command_arm(self.q_cmd2, now)
            if self.settled(now):
                self.start_look(self.q_cmd2, now)
        elif self.item_state == 'LOOK':
            self.command_arm(self.q_cmd2, now)
            if self.img is not None and self.img_seq > self.last_decode_seq:
                self.last_decode_seq = self.img_seq
                rgb = image_from_msg(self.img)
                payload = decode_label(rgb)
                if payload:
                    self.frames[inv.label_key(slot, lv)] = rgb
                    self.record(slot, lv, payload, now)
                    self.item = None
                    return
            if now - self.item_t > self.look_time:
                key = inv.label_key(slot, lv)
                if self.img is not None:
                    rgb = image_from_msg(self.img)
                    self.failed[key] = rgb
                    self.get_logger().info(
                        f'{key}: no QR found; last frame {rgb.shape[1]}x'
                        f'{rgb.shape[0]}, contrast {float(rgb.std()):.1f}, '
                        f'joints {[round(self.joints.get(j, 0), 2) for j in JOINT_TOPICS]}, '
                        f'wanted {[round(self.q_target[j], 2) for j in JOINT_TOPICS]}')
                if self.item not in self.retried:
                    # one retry, after turning to face the rack
                    self.retried.add(self.item)
                    self.force_turn.add(self.item)
                    self.queue.insert(0, self.item)
                    self.item = None
                    return
                self.record(slot, lv, None, now)
                self.item = None

    def record(self, slot, lv, payload, now, note=''):
        key = inv.label_key(slot, lv)
        self.reads[key] = payload
        verdict = inv.classify(key, payload)
        self.get_logger().info(f'{key}: read {payload!r} -> {verdict}'
                               f'{" (" + note + ")" if note else ""}')
        self.send({'event': 'read', 'label': key, 'read': payload,
                   'verdict': verdict})

    def arm_stats(self):
        return {'looks': len(self.arm_errors),
                'second_moves': self.second_moves,
                'worst_error': max(self.arm_errors, default=0.0)}

    # --- results ----------------------------------------------------------
    def finish(self, t, completed):
        self.finished_at = t
        if self.audit_time is not None:
            t = self.audit_time          # report the audit's own duration
        rep = inv.build_report(self.reads)
        rep.update({'completed': completed, 'duration_s': t,
                    'pose_source': self.pose_source,
                    'stops': self.stop_log, 'arm': self.arm_stats()})
        if self.deliver:
            rep['delivery'] = self.delivery.result
        a = rep['arm']
        self.get_logger().info(
            f'Arm: {a["looks"]} looks, {a["second_moves"]} second moves, '
            f'worst error {a["worst_error"]:.4f}')
        self.write_outputs(rep)
        self.send({'event': 'complete', 'completed': completed, 't': t,
                   'summary': {k: v for k, v in rep.items()
                               if k not in ('rows', 'stops')}})
        self.get_logger().info(
            f'Audit {"complete" if completed else "stopped"} in {t:.0f} s: '
            f'{rep["discrepancies_found"]}/{rep["discrepancies_in_scope"]} '
            f'discrepancies found, {rep["false_alarms"]} false alarms')

    def write_outputs(self, rep):
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, 'audit_results.csv'), 'w',
                  newline='') as f:
            w = csv.DictWriter(f, ['label', 'expected', 'read', 'verdict',
                                   'truth', 'correct'])
            w.writeheader()
            w.writerows(rep['rows'])
        with open(os.path.join(self.out_dir, 'audit.json'), 'w') as f:
            json.dump({k: v for k, v in rep.items() if k != 'rows'}, f,
                      indent=2)
        lines = ['# Shelf audit report', '',
                 f'- Labels scanned: {rep["scanned"]}',
                 f'- Labels read correctly: {rep["labels_read_correctly"]} '
                 f'of {rep["labels_present"]} present',
                 f'- Discrepancies found: {rep["discrepancies_found"]} of '
                 f'{rep["discrepancies_in_scope"]} in scope',
                 f'- False alarms: {rep["false_alarms"]}',
                 f'- Duration: {rep["duration_s"]:.0f} s (simulated), '
                 f'navigating on {rep["pose_source"]}', '',
                 '| Label | Expected | Read | Verdict |', '|---|---|---|---|']
        for r in rep['rows']:
            if r['verdict'] != 'OK':
                lines.append(f'| {r["label"]} | {r["expected"]} | '
                             f'{r["read"] or "-"} | {r["verdict"]} |')
        with open(os.path.join(self.out_dir, 'audit_summary.md'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        try:
            import cv2
            img_dir = os.path.join(self.out_dir, 'images')
            os.makedirs(img_dir, exist_ok=True)
            for key, rgb in self.frames.items():
                cv2.imwrite(os.path.join(img_dir, f'{key}.png'),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            for key, rgb in self.failed.items():
                cv2.imwrite(os.path.join(img_dir, f'{key}_FAILED.png'),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except ImportError:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = AuditNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node.drive()
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
