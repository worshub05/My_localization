"""The delivery stage of the mission: fetch a parcel, take it to packing.

Runs inside audit_node as a generator: one `next()` per control tick. The
gripper holds the parcel with Gazebo's detachable joint, not by friction.
"""
import math
import os
import subprocess

from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, Float64, String

from my_localization import delivery_core as dc
from my_localization import fiducials as fid
from my_localization import manipulator as mp
from my_localization.controller import PathFollower
from my_localization.shelf_scanner import image_from_msg


class Delivery:

    def __init__(self, node):
        self.node = node
        self.state = ''
        self.parcel = None              # ground truth, for the report only
        self.result = {'picked': False, 'placed': False, 'error_m': None}
        self.pubs = {n: node.create_publisher(Empty, f'parcel/{n}', 10)
                     for n in ('attach', 'detach')}
        self.fingers = [node.create_publisher(Float64, t, 10)
                        for t in ('finger_l_cmd', 'finger_r_cmd')]
        node.create_subscription(String, 'parcel/state', self.on_state, 10)
        node.create_subscription(Odometry, 'parcel/odom', self.on_parcel, 10)

    def on_state(self, msg):
        self.state = msg.data

    def on_parcel(self, msg):
        p = msg.pose.pose.position
        self.parcel = (p.x, p.y, p.z)

    def log(self, text):
        self.node.get_logger().info(f'Delivery: {text}')

    def clock(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def where(self, label):
        """Log the parcel and the pose error (ground truth, for debugging)."""
        n = self.node
        if self.parcel is None or n.truth is None:
            return
        x, y, z = self.parcel
        turn = math.remainder(n.pose[2] - n.truth[2], math.tau)
        self.log(f'{label}: parcel off target x {x - dc.PLACE_XY[0]:+.3f} '
                 f'y {y - dc.PLACE_XY[1]:+.3f} z {z - dc.PARCEL_Z:+.3f}, '
                 f'pose error {math.dist(n.pose[:2], n.truth[:2]):.3f} m '
                 f'{math.degrees(turn):+.1f} deg')

    # --- steps (generators that yield once per tick) ----------------------
    def wait(self, seconds):
        end = self.clock() + seconds
        while self.clock() < end:
            yield

    def spawn(self):
        """Put the parcel on its table and let go of it.

        Gazebo's detachable joint attaches as soon as the parcel appears,
        so this is done while the arm is folded and the robot is still.
        """
        from ament_index_python.packages import get_package_share_directory
        sdf = os.path.join(get_package_share_directory('my_localization'),
                           'worlds', 'parcel.sdf')
        subprocess.Popen(
            ['gz', 'service', '-s', '/world/warehouse_world/create',
             '--reqtype', 'gz.msgs.EntityFactory', '--reptype',
             'gz.msgs.Boolean', '--timeout', '5000', '--req',
             f'sdf_filename: "{sdf}"'], stdout=subprocess.DEVNULL)
        end = self.clock() + 20.0
        while self.state != 'detached' and self.clock() < end:
            self.pubs['detach'].publish(Empty())
            yield
        state = self.state or 'no reply'
        self.log(f'parcel on the pick table, gripper joint {state}')
        yield from self.wait(1.0)

    def arm(self, q):
        while True:
            now = self.clock()
            self.node.command_arm(q, now)
            if self.node.settled(now):
                return
            yield

    def grip(self, value):
        for pub in self.fingers:
            pub.publish(Float64(data=value))
        yield from self.wait(1.0)

    def joint(self, want):
        """Attach or detach and wait for Gazebo to confirm (max 3 s)."""
        end = self.clock() + 3.0
        while self.state != want + 'ed' and self.clock() < end:
            self.pubs[want].publish(Empty())
            yield
        self.log(f'gripper joint {self.state or "unconfirmed"}')

    def pick(self):
        n = self.node
        face = (dc.PICK_XY[0], dc.PICK_XY[1] + dc.PARCEL[1] / 2,
                dc.PARCEL_Z + dc.TAG_DZ)
        look = mp.aim_camera(n.pose, face, 0.22)
        if look is None:
            self.log('parcel out of reach, not picked')
            return
        yield from self.grip(dc.OPEN)
        high = look['lift_joint'] + 0.15
        yield from self.arm(dict(mp.STOW, lift_joint=high))
        yield from self.arm(dict(look, lift_joint=high))
        yield from self.arm(look)
        detector, point, end = fid.make_detector(), None, self.clock() + 4.0
        yield from self.wait(0.3)
        while point is None and self.clock() < end:
            if n.img is not None:
                point = dc.locate_parcel(image_from_msg(n.img), n.joints,
                                         detector)
            yield
        grasp = None if point is None else dc.grasp_joints(point)
        if grasp is None:
            self.log('parcel tag not found or out of reach, not picked')
            yield from self.arm(mp.STOW)
            return
        nominal = dc.base_point(n.pose, dc.PICK_XY, dc.PARCEL_Z)
        self.log(f'camera found the parcel {math.dist(point, nominal):.3f} m '
                 'from where the pose estimate put it')
        above = dict(grasp, lift_joint=grasp['lift_joint'] + 0.12)
        yield from self.arm(dict(look, lift_joint=above['lift_joint']))
        yield from self.arm(above)
        yield from self.arm(grasp)
        yield from self.grip(dc.CLOSED)
        yield from self.joint('attach')
        yield from self.arm(above)
        self.carry = dict(mp.STOW, lift_joint=above['lift_joint'])
        yield from self.arm(self.carry)
        self.result['picked'] = True

    def aim_at_table(self):
        point = dc.base_point(self.node.pose, dc.PLACE_XY, dc.PARCEL_Z + 0.005)
        return point, dc.grasp_joints(point)

    def place(self):
        yield from self.wait(1.5)            # let the robot come to rest
        first, down = self.aim_at_table()
        if down is None:
            self.log('table out of reach, parcel not placed')
            return
        yield from self.arm(dict(down, lift_joint=down['lift_joint'] + 0.12))
        # the base may have moved while the arm swung round: aim again
        point, again = self.aim_at_table()
        down = again or down
        self.log(f'aim corrected by {math.dist(first, point):.3f} m')
        above = dict(down, lift_joint=down['lift_joint'] + 0.12)
        yield from self.arm(above)
        yield from self.arm(down)
        self.log(f'arm error at release {self.node.arm_error(down):.3f}')
        self.where('before release')
        yield from self.joint('detach')
        yield from self.grip(dc.OPEN)
        self.where('gripper open')
        yield from self.arm(above)
        self.where('arm lifted')
        yield from self.arm(dict(mp.STOW, lift_joint=above['lift_joint']))
        yield from self.arm(mp.STOW)

    def run(self):
        n = self.node
        follower = PathFollower(dc.route(), v_max=0.4, w_max=0.8, dwell=0.0)
        start = self.clock()
        carry_q = mp.STOW
        self.log('going to fetch the parcel')
        while not follower.done:
            v, w, events = follower.command(n.pose, self.clock() - start)
            n.command_arm(carry_q, self.clock())
            n.drive(v, w)
            for kind, tag in events:
                if kind == 'arrived':
                    n.drive()
                    if tag == 'PICK':
                        yield from self.pick()
                        if self.result['picked']:
                            carry_q = self.carry
                    elif tag == 'PLACE' and self.result['picked']:
                        yield from self.place()
                        carry_q = mp.STOW
            yield
        n.drive()
        yield from self.wait(1.0)
        self.where('at the end')
        if self.parcel is not None:
            err = math.dist(self.parcel[:2], dc.PLACE_XY)
            on_table = abs(self.parcel[2] - dc.PARCEL_Z) < 0.03
            self.result.update(error_m=err, placed=on_table and err < 0.10)
        r = self.result
        err = 'unknown' if r['error_m'] is None else f'{r["error_m"]:.3f} m'
        self.log(f'finished: picked={r["picked"]} placed={r["placed"]} '
                 f'placement error {err}')
