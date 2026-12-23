"""Mobile manipulator geometry: lift + 3-joint arm + end effector.

Pure Python/NumPy, no ROS. The same numbers are used to build the
Gazebo model (scripts/generate_manipulator_world.py) and to compute where
the end-effector camera is looking (forward kinematics), so detections
made by the camera can later be placed on the warehouse map.

Joints (all commanded by position):
    lift_joint      prismatic z   raises the arm carriage     0 .. 0.80 m
    arm_yaw_joint   revolute  z   swings the arm left/right  -2.0 .. 2.0 rad
    shoulder_joint  revolute  y   pitch (+ = tip points down)
    elbow_joint     revolute  y
    wrist_joint     revolute  y
    finger_l_joint, finger_r_joint   prismatic, 0 (open) .. 0.04 m (closed)

Frames: base_link is the chassis centre (x forward, y left, z up). Each
arm link points along its own +x axis, so with all joints at zero the arm
is straight and level, pointing forward.
"""
import numpy as np

# Base geometry (m)
BASE_SIZE = (0.60, 0.40, 0.12)
WHEEL_RADIUS = 0.10
WHEEL_SEPARATION = 0.48
CASTER_X = 0.25

# Arm geometry (m)
CARRIAGE_XYZ = (-0.14, 0.0, 0.35)        # carriage at lift = 0, in base_link
SHOULDER_Z = 0.08                        # yaw axis above the carriage origin
UPPER_ARM = 0.35
FOREARM = 0.30
WRIST = 0.08
EE_LENGTH = 0.10
PALM_LENGTH = 0.06                       # fingers reach past the palm
EE_CAMERA_X = 0.06                       # camera position along ee_link
EE_CAMERA_Z = 0.04                       # camera height above the ee_link axis
BASE_Z = WHEEL_RADIUS                    # base_link centre height above floor

LIMITS = {
    'lift_joint': (0.0, 0.80),
    'arm_yaw_joint': (-2.0, 2.0),
    'shoulder_joint': (-1.5, 1.5),
    'elbow_joint': (-2.6, 2.6),
    'wrist_joint': (-1.5, 1.5),
    'finger_l_joint': (0.0, 0.04),
    'finger_r_joint': (0.0, 0.04),
}
ARM_JOINTS = ('lift_joint', 'arm_yaw_joint', 'shoulder_joint', 'elbow_joint',
              'wrist_joint')

# Sensor mounts on base_link: (x, y, z) in metres
LIDAR_XYZ = (0.22, 0.0, 0.10)
IMU_XYZ = (0.0, 0.0, 0.0)
FRONT_CAMERA_XYZ = (0.27, 0.0, 0.20)
FRONT_CAMERA_PITCH = 0.15          # rad, nose up (tags are above the camera)
FRONT_CAMERA_HFOV = 1.2
FRONT_CAMERA_PITCH = 0.15          # rad, nose up (tags are above the camera)
FRONT_CAMERA_HFOV = 1.2

# Folded pose used while driving: the end effector stays inside the chassis
STOW = {'lift_joint': 0.0, 'arm_yaw_joint': 0.0, 'shoulder_joint': -1.5,
        'elbow_joint': 2.5, 'wrist_joint': -1.0}


def clamp_joints(q):
    """Clip a dict of joint targets to the joint limits."""
    return {k: min(max(v, LIMITS[k][0]), LIMITS[k][1]) for k, v in q.items()}


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0],
                     [0, 0, 0, 1.0]])


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0],
                     [0, 0, 0, 1.0]])


def _t(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def ee_pose_in_base(q):
    """4x4 pose of ee_link in base_link for joint values q (a dict)."""
    cx, cy, cz = CARRIAGE_XYZ
    m = _t(cx, cy, cz + q.get('lift_joint', 0.0))
    m = m @ _t(0, 0, SHOULDER_Z) @ _rz(q.get('arm_yaw_joint', 0.0))
    m = m @ _ry(q.get('shoulder_joint', 0.0)) @ _t(UPPER_ARM, 0, 0)
    m = m @ _ry(q.get('elbow_joint', 0.0)) @ _t(FOREARM, 0, 0)
    m = m @ _ry(q.get('wrist_joint', 0.0)) @ _t(WRIST, 0, 0)
    return m


def camera_pose_in_base(q):
    """4x4 pose of the end-effector camera (looks along its +x)."""
    return ee_pose_in_base(q) @ _t(EE_CAMERA_X, 0, EE_CAMERA_Z)


def camera_pose_in_world(base_pose, q):
    """Camera pose in the world for a base pose (x, y, yaw) and joints q."""
    x, y, yaw = base_pose
    return (_t(x, y, BASE_Z) @ _rz(yaw)) @ camera_pose_in_base(q)


def camera_axis_in_world(base_pose, q):
    """(position, unit viewing direction) of the EE camera in the world."""
    m = camera_pose_in_world(base_pose, q)
    return m[:3, 3].copy(), m[:3, 0].copy()


def pose_to_quat_xyzw(m):
    """Quaternion (x, y, z, w) of the rotation part of a 4x4 pose."""
    r = m[:3, :3]
    tr = np.trace(r)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(r[i, i] - r[j, j] - r[k, k] + 1.0) * 2
    q = [0.0] * 4
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return tuple(q)


def aim_camera(base_pose, target, standoff=0.35):
    """Joint targets that put the EE camera `standoff` m from `target`,
    looking straight at it with a level camera.

    base_pose: (x, y, yaw) of base_link; target: (x, y, z) in the world.
    Returns a dict of the five arm joints, or None if unreachable.
    """
    bx, by, byaw = base_pose
    cx, cy, cz = CARRIAGE_XYZ
    c, s = np.cos(byaw), np.sin(byaw)
    ax, ay = bx + c * cx - s * cy, by + s * cx + c * cy      # yaw axis (world)
    tx, ty, tz = target
    dist = float(np.hypot(tx - ax, ty - ay))
    yaw = float(np.arctan2(ty - ay, tx - ax) - byaw)
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    lift = tz - EE_CAMERA_Z - (BASE_Z + cz + SHOULDER_Z)
    r = dist - standoff - EE_CAMERA_X - WRIST         # wrist-joint reach
    cos_e = (r * r - UPPER_ARM ** 2 - FOREARM ** 2) / (2 * UPPER_ARM * FOREARM)
    if abs(cos_e) > 1.0 or r <= 0.0:
        return None
    elbow = float(np.arccos(cos_e))
    phi1 = -np.arctan2(FOREARM * np.sin(-elbow), UPPER_ARM + FOREARM * cos_e)
    shoulder = float(-phi1)
    wrist = -(shoulder + elbow)
    q = {'lift_joint': float(lift), 'arm_yaw_joint': yaw,
         'shoulder_joint': shoulder, 'elbow_joint': elbow,
         'wrist_joint': float(wrist)}
    for k, v in q.items():
        lo, hi = LIMITS[k]
        if not lo <= v <= hi:
            return None
    return q
