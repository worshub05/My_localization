# flake8: noqa: E501
"""Generate worlds/warehouse_manipulator.sdf: the warehouse plus a mobile
manipulator (differential-drive base, lift, 3-joint arm, gripper, end-effector
RGB camera, front RGB-D camera, 2D LiDAR and IMU) for Gazebo Harmonic.

Reuses the racks/markers/walls from generate_warehouse_world.py so the world
always matches my_localization/warehouse.py.

    python3 scripts/generate_manipulator_world.py                 # ogre2
    python3 scripts/generate_manipulator_world.py --render ogre   # if ogre2 fails on WSL
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import generate_warehouse_world as g  # noqa: E402
from my_localization import inventory as inv  # noqa: E402
from my_localization import delivery_core as dc  # noqa: E402
from my_localization import manipulator as mp  # noqa: E402
import make_labels  # noqa: E402
from my_localization import fiducials as fid  # noqa: E402

GRAY = '0.30 0.30 0.33 1'
YELLOW = '0.95 0.75 0.05 1'
BLUE = '0.10 0.30 0.90 1'
BLACK = '0.08 0.08 0.08 1'


def mat(c):
    return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>'


def box_inertia(m, sx, sy, sz):
    return (m / 12 * (sy * sy + sz * sz), m / 12 * (sx * sx + sz * sz),
            m / 12 * (sx * sx + sy * sy))


def inertial(m, size, x=0.0):
    ixx, iyy, izz = (max(v, 1e-3) for v in box_inertia(m, *size))
    return (f'<inertial><pose>{x:g} 0 0 0 0 0</pose><mass>{m}</mass><inertia><ixx>{ixx:.5f}</ixx>'
            f'<iyy>{iyy:.5f}</iyy><izz>{izz:.5f}</izz></inertia></inertial>')


def solid(x, size):
    """Collision box centred x along the link, with its contact sensor."""
    w, d, h = size
    return (f'        <collision name="c"><pose>{x:g} 0 0 0 0 0</pose>'
            f'<geometry><box><size>{w:g} {d:g} {h:g}</size></box></geometry></collision>\n'
            f'        <sensor name="touch" type="contact"><always_on>1</always_on>'
            f'<update_rate>20</update_rate><contact><collision>c</collision>'
            f'<topic>arm_contacts</topic></contact></sensor>')


def solid(x, size):
    """Collision box centred x along the link, with its contact sensor."""
    w, d, h = size
    return (f'        <collision name="c"><pose>{x:g} 0 0 0 0 0</pose>'
            f'<geometry><box><size>{w:g} {d:g} {h:g}</size></box></geometry></collision>\n'
            f'        <sensor name="touch" type="contact"><always_on>1</always_on>'
            f'<update_rate>20</update_rate><contact><collision>c</collision>'
            f'<topic>arm_contacts</topic></contact></sensor>')


def solid(x, size):
    """Collision box centred x along the link, with its contact sensor."""
    w, d, h = size
    return (f'        <collision name="c"><pose>{x:g} 0 0 0 0 0</pose>'
            f'<geometry><box><size>{w:g} {d:g} {h:g}</size></box></geometry></collision>\n'
            f'        <sensor name="touch" type="contact"><always_on>1</always_on>'
            f'<update_rate>20</update_rate><contact><collision>c</collision>'
            f'<topic>arm_contacts</topic></contact></sensor>')


def arm_link(name, rel_to, pose, length, mass, color=GRAY, thick=0.05,
             extra='', width=None):
    """Link that extends along +x for `length` (visual only, no collision)."""
    size = (length, thick, thick)
    return f'''      <link name="{name}">
        <pose relative_to="{rel_to}">{pose}</pose>
        {inertial(mass, size, length / 2)}
{solid(length / 2, (length, width or thick, thick))}
        <visual name="v"><pose>{length / 2:g} 0 0 0 0 0</pose>
          <geometry><box><size>{length} {thick} {thick}</size></box></geometry>{mat(color)}</visual>
{extra}
      </link>'''


def revolute(name, parent, child, axis, lo, hi, damping=0.5):
    return (f'      <joint name="{name}" type="revolute"><parent>{parent}</parent>'
            f'<child>{child}</child><axis><xyz>{axis}</xyz><limit><lower>{lo}</lower>'
            f'<upper>{hi}</upper><effort>60</effort></limit>'
            f'<dynamics><damping>{damping}</damping></dynamics></axis></joint>')


def prismatic(name, parent, child, axis, lo, hi, effort=400, damping=5.0):
    return (f'      <joint name="{name}" type="prismatic"><parent>{parent}</parent>'
            f'<child>{child}</child><axis><xyz>{axis}</xyz><limit><lower>{lo}</lower>'
            f'<upper>{hi}</upper><effort>{effort}</effort></limit>'
            f'<dynamics><damping>{damping}</damping></dynamics></axis></joint>')


def controller(joint, topic, p, i, d, cmax, imax=1, offset=0):
    return (f'      <plugin filename="gz-sim-joint-position-controller-system" '
            f'name="gz::sim::systems::JointPositionController">'
            f'<joint_name>{joint}</joint_name><topic>{topic}</topic>'
            f'<p_gain>{p}</p_gain><i_gain>{i}</i_gain><d_gain>{d}</d_gain>'
            f'<i_max>{imax}</i_max><i_min>-{imax}</i_min>'
            f'<cmd_offset>{offset}</cmd_offset>'
            f'<cmd_max>{cmax}</cmd_max><cmd_min>-{cmax}</cmd_min></plugin>')


def manipulator_block(name='mobile_manipulator'):
    bx, by, bz = mp.BASE_SIZE
    R, sep = mp.WHEEL_RADIUS, mp.WHEEL_SEPARATION
    cx, cy, cz = mp.CARRIAGE_XYZ
    z_model = R                                   # wheel centre on the ground
    base_geom = f'<geometry><box><size>{bx} {by} {bz}</size></box></geometry>'
    caster_z = -(R - 0.04)
    cast = ''.join(
        f'<collision name="caster_{n}"><pose>{x:g} 0 {caster_z:g} 0 0 0</pose>'
        f'<geometry><sphere><radius>0.04</radius></sphere></geometry>'
        f'<surface><friction><ode><mu>0</mu><mu2>0</mu2></ode></friction></surface></collision>'
        for n, x in (('f', mp.CASTER_X), ('r', -mp.CASTER_X)))

    lx, ly, lz = mp.LIDAR_XYZ
    fx, fy, fz = mp.FRONT_CAMERA_XYZ
    ix, iy, iz = mp.IMU_XYZ
    base = f'''      <link name="base_link">
        {inertial(16.0, mp.BASE_SIZE)}
        <collision name="c">{base_geom}</collision>
        <visual name="v">{base_geom}{mat(BLUE)}</visual>
        {cast}
        <visual name="column"><pose>{cx - 0.06:g} 0 {bz / 2 + 0.55:g} 0 0 0</pose>
          <geometry><box><size>0.06 0.10 1.10</size></box></geometry>{mat(GRAY)}</visual>
        <visual name="lidar_vis"><pose>{lx:g} {ly:g} {lz - 0.02:g} 0 0 0</pose>
          <geometry><cylinder><radius>0.04</radius><length>0.05</length></cylinder></geometry>{mat(BLACK)}</visual>
        <visual name="head_vis"><pose>{fx - 0.02:g} {fy:g} {fz - 0.04:g} 0 0 0</pose>
          <geometry><box><size>0.04 0.14 0.05</size></box></geometry>{mat(BLACK)}</visual>
        <sensor name="lidar" type="gpu_lidar">
          <pose>{lx:g} {ly:g} {lz:g} 0 0 0</pose>
          <topic>scan</topic><update_rate>10</update_rate><always_on>1</always_on>
          <lidar>
            <scan><horizontal><samples>360</samples><resolution>1</resolution>
              <min_angle>-1.8</min_angle><max_angle>1.8</max_angle></horizontal>
              <vertical><samples>1</samples><min_angle>0</min_angle><max_angle>0</max_angle></vertical></scan>
            <range><min>0.1</min><max>12.0</max><resolution>0.01</resolution></range>
          </lidar>
        </sensor>
        <sensor name="imu" type="imu">
          <pose>{ix:g} {iy:g} {iz:g} 0 0 0</pose>
          <topic>imu</topic><update_rate>100</update_rate><always_on>1</always_on>
          <imu><angular_velocity><z><noise type="gaussian"><mean>0</mean>
            <stddev>0.005</stddev><bias_mean>0.003</bias_mean>
            <bias_stddev>0.001</bias_stddev></noise></z></angular_velocity></imu>
        </sensor>
        <sensor name="front_rgbd" type="rgbd_camera">
          <pose>{fx:g} {fy:g} {fz:g} 0 {-mp.FRONT_CAMERA_PITCH:g} 0</pose>
          <topic>front_rgbd</topic><update_rate>10</update_rate><always_on>1</always_on>
          <camera><horizontal_fov>{mp.FRONT_CAMERA_HFOV:g}</horizontal_fov>
            <image><width>424</width><height>240</height></image>
            <clip><near>0.1</near><far>8.0</far></clip></camera>
        </sensor>
      </link>'''

    def wheel(n, y):
        return f'''      <link name="{n}">
        <pose relative_to="base_link">0 {y:g} {R - z_model + 0:g} -1.5707 0 0</pose>
        <inertial><mass>0.8</mass><inertia><ixx>0.002</ixx><iyy>0.002</iyy><izz>0.002</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>{R}</radius><length>0.04</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{R}</radius><length>0.04</length></cylinder></geometry>{mat(BLACK)}</visual>
      </link>'''

    carriage = f'''      <link name="lift_link">
        <pose relative_to="base_link">{cx:g} {cy:g} {cz:g} 0 0 0</pose>
        {inertial(1.5, (0.08, 0.14, 0.10))}
{solid(0, (0.08, 0.14, 0.10))}
        <visual name="v"><geometry><box><size>0.08 0.14 0.10</size></box></geometry>{mat(YELLOW)}</visual>
      </link>'''

    fingers = ''.join(f'''      <link name="finger_{s}">
        <pose relative_to="ee_link">0.085 {y:g} 0 0 0 0</pose>
        {inertial(0.05, (0.06, 0.012, 0.03))}
{solid(0, (0.06, 0.012, 0.03))}
        <visual name="v"><geometry><box><size>0.06 0.012 0.03</size></box></geometry>{mat(BLACK)}</visual>
      </link>''' for s, y in (('l', 0.05), ('r', -0.05)))

    ee_extra = f'''        <visual name="palm"><pose>{mp.PALM_LENGTH / 2:g} 0 0 0 0 0</pose>
          <geometry><box><size>{mp.PALM_LENGTH} 0.12 0.05</size></box></geometry>{mat(YELLOW)}</visual>
        <sensor name="ee_camera" type="camera">
          <pose>{mp.EE_CAMERA_X:g} 0 {mp.EE_CAMERA_Z:g} 0 0 0</pose>
          <topic>ee_camera/image</topic><update_rate>10</update_rate><always_on>1</always_on>
          <camera><horizontal_fov>1.05</horizontal_fov>
            <image><width>640</width><height>480</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>10.0</far></clip></camera>
        </sensor>'''

    links = [
        base, wheel('left_wheel', sep / 2), wheel('right_wheel', -sep / 2),
        carriage,
        arm_link('shoulder_link', 'lift_link', f'0 0 {mp.SHOULDER_Z:g} 0 0 0', 0.06, 0.4, YELLOW, 0.08),
        arm_link('upper_arm', 'shoulder_link', '0 0 0 0 0 0', mp.UPPER_ARM, 0.8),
        arm_link('forearm', 'upper_arm', f'{mp.UPPER_ARM:g} 0 0 0 0 0', mp.FOREARM, 0.6),
        arm_link('wrist_link', 'forearm', f'{mp.FOREARM:g} 0 0 0 0 0', mp.WRIST, 0.3, YELLOW, 0.06),
        arm_link('ee_link', 'wrist_link', f'{mp.WRIST:g} 0 0 0 0 0', mp.PALM_LENGTH, 0.5, GRAY, 0.05, ee_extra, width=0.12),
        fingers,
    ]
    L = mp.LIMITS
    joints = [
        f'      <joint name="left_wheel_joint" type="revolute"><parent>base_link</parent><child>left_wheel</child><axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>',
        f'      <joint name="right_wheel_joint" type="revolute"><parent>base_link</parent><child>right_wheel</child><axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>',
        prismatic('lift_joint', 'base_link', 'lift_link', '0 0 1', *L['lift_joint']),
        revolute('arm_yaw_joint', 'lift_link', 'shoulder_link', '0 0 1', *L['arm_yaw_joint']),
        revolute('shoulder_joint', 'shoulder_link', 'upper_arm', '0 1 0', *L['shoulder_joint']),
        revolute('elbow_joint', 'upper_arm', 'forearm', '0 1 0', *L['elbow_joint']),
        revolute('wrist_joint', 'forearm', 'wrist_link', '0 1 0', *L['wrist_joint']),
        f'      <joint name="ee_fixed" type="fixed"><parent>wrist_link</parent><child>ee_link</child></joint>',
        prismatic('finger_l_joint', 'ee_link', 'finger_l', '0 -1 0', *L['finger_l_joint'], effort=40, damping=1.0),
        prismatic('finger_r_joint', 'ee_link', 'finger_r', '0 1 0', *L['finger_r_joint'], effort=40, damping=1.0),
    ]
    plugins = [
        '''      <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
        <parent_link>ee_link</parent_link><child_model>parcel</child_model><child_link>link</child_link>
        <detach_topic>/parcel/detach</detach_topic><attach_topic>/parcel/attach</attach_topic>
        <output_topic>/parcel/state</output_topic>
        <suppress_child_warning>true</suppress_child_warning>
      </plugin>''',
        f'''      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint><right_joint>right_wheel_joint</right_joint>
        <wheel_separation>{sep}</wheel_separation><wheel_radius>{R}</wheel_radius>
        <topic>cmd_vel</topic><odom_topic>odom</odom_topic>
        <frame_id>odom</frame_id><child_frame_id>base_link</child_frame_id>
        <odom_publisher_frequency>30</odom_publisher_frequency>
        <max_linear_velocity>1.0</max_linear_velocity><max_angular_velocity>2.0</max_angular_velocity>
        <max_linear_acceleration>1.0</max_linear_acceleration><max_angular_acceleration>2.0</max_angular_acceleration>
      </plugin>''',
        '''      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame>
        <odom_topic>ground_truth</odom_topic><odom_publish_frequency>30</odom_publish_frequency>
        <dimensions>2</dimensions>
      </plugin>''',
        '''      <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
        <topic>joint_states</topic>
      </plugin>''',
        controller('lift_joint', 'lift_cmd', 1500, 2000, 170, 400, 10, 41),
        controller('arm_yaw_joint', 'arm_yaw_cmd', 60, 0.5, 8, 40),
        controller('shoulder_joint', 'shoulder_cmd', 250, 500, 20, 60, 25),
        controller('elbow_joint', 'elbow_cmd', 150, 200, 12, 40, 10),
        controller('wrist_joint', 'wrist_cmd', 40, 50, 1.2, 15, 2),
        controller('finger_l_joint', 'finger_l_cmd', 300, 0, 20, 40),
        controller('finger_r_joint', 'finger_r_cmd', 300, 0, 20, 40),
    ]
    return (f'    <model name="{name}">\n      <pose>0 0 {z_model:g} 0 0 0</pose>\n'
            + '\n'.join(links) + '\n' + '\n'.join(joints) + '\n\n'
            + '\n'.join(plugins) + '\n    </model>')


def label_models():
    """Thin boxes carrying the QR textures, on the rack faces."""
    out = []
    t, sz = inv.LABEL_THICKNESS, inv.LABEL_SIZE
    for slot in inv.all_slots():
        for lv in range(len(inv.LEVEL_Z)):
            key = inv.label_key(slot, lv)
            if inv.actual_sku(key) is None:
                continue
            (x, y, z), (nx, ny) = inv.label_pose(slot, lv)
            tex = os.path.join(make_labels.TEX_DIR, f'{key}.png')
            out.append(
                f'    <model name="label_{key}"><static>true</static>'
                f'<pose>{x:g} {y:g} {z:g} 0 0 0</pose><link name="l">'
                f'<visual name="v"><geometry><box><size>{sz} {t} {sz}</size>'
                f'</box></geometry><material><ambient>1 1 1 1</ambient>'
                f'<diffuse>1 1 1 1</diffuse><pbr><metal>'
                f'<albedo_map>{tex}</albedo_map><metalness>0.0</metalness>'
                f'<roughness>1.0</roughness></metal></pbr></material>'
                f'</visual></link></model>')
    return '\n'.join(out)


TAG_DIR = os.path.join(make_labels.TEX_DIR, 'tags')


def make_tag_textures():
    """One ArUco plate texture per marker id."""
    import cv2
    os.makedirs(TAG_DIR, exist_ok=True)
    for i in [*range(len(g.wh.MARKERS)), dc.TAG_ID]:
        cv2.imwrite(os.path.join(TAG_DIR, f'tag_{i}.png'), fid.tag_texture(i))


def tag_marker(i, x, y, nx, ny):
    """Plate carrying the ArUco tag for marker i (replaces the stand-in)."""
    t, s = 0.01, fid.PLATE_SIZE
    sx, sy = (t, s) if nx else (s, t)
    tex = os.path.join(TAG_DIR, f'tag_{i}.png')
    return (f'    <model name="tag_{i}"><static>true</static>'
            f'<pose>{x:g} {y:g} {g.wh.MARKER_HEIGHT:g} 0 0 0</pose>'
            f'<link name="l"><visual name="v"><geometry><box><size>{sx} {sy} '
            f'{s}</size></box></geometry><material><ambient>1 1 1 1</ambient>'
            f'<diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>{tex}'
            f'</albedo_map><metalness>0.0</metalness><roughness>1.0</roughness>'
            f'</metal></pbr></material></visual></link></model>')


def delivery_models():
    """Two tables for the world, and worlds/parcel.sdf."""
    def box(size):
        return f'<geometry><box><size>{size}</size></box></geometry>'

    def colour(c):
        return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>'

    out = []
    for name, (x, y) in (('pick_table', dc.PICK_XY), ('place_table', dc.PLACE_XY)):
        top = box(f'{dc.TABLE_SIDE} {dc.TABLE_SIDE} {dc.TABLE_TOP}')
        out.append(f'    <model name="{name}"><static>true</static>'
                   f'<pose>{x:g} {y:g} {dc.TABLE_TOP / 2:g} 0 0 0</pose><link name="l">'
                   f'<collision name="c">{top}</collision>'
                   f'<visual name="v">{top}{colour(GRAY)}</visual></link></model>')
    w, d, h = dc.PARCEL
    body = box(f'{w} {d} {h}')
    tag = os.path.join(TAG_DIR, f'tag_{dc.TAG_ID}.png')
    parcel = (
        f'<model name="parcel"><pose>{dc.PICK_XY[0]:g} {dc.PICK_XY[1]:g} {dc.PARCEL_Z:g} 0 0 0</pose>'
        f'<link name="link">{inertial(0.1, dc.PARCEL)}'
        f'<collision name="c">{body}</collision><visual name="v">{body}{colour(YELLOW)}</visual>'
        f'<visual name="tag"><pose>0 {d / 2 + 0.001:g} {dc.TAG_DZ:g} 0 0 0</pose>'
        f'{box(f"{dc.TAG_PLATE} 0.001 {dc.TAG_PLATE}")}<material><ambient>1 1 1 1</ambient>'
        f'<diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>{tag}</albedo_map>'
        f'<metalness>0.0</metalness><roughness>1.0</roughness></metal></pbr></material></visual></link>'
        f'<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">'
        f'<odom_frame>world</odom_frame><robot_base_frame>link</robot_base_frame>'
        f'<odom_topic>/parcel/odom</odom_topic><dimensions>3</dimensions></plugin></model>')
    with open(os.path.join(ROOT, 'worlds', 'parcel.sdf'), 'w') as f:
        f.write(f'<?xml version="1.0"?>\n<sdf version="1.9">{parcel}</sdf>\n')
    return '\n'.join(out)


def world_plugins(render):
    return f'''    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>{render}</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>'''


def video_cameras(text):
    """Cameras used only while recording: one follows, one sees everything."""
    def camera(name, pose, fov, width, height):
        return (f'<sensor name="{name}" type="camera"><pose>{pose}</pose>'
                f'<topic>{name}/image</topic><update_rate>10</update_rate><always_on>1</always_on>'
                f'<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{width}</width>'
                f'<height>{height}</height><format>R8G8B8</format></image>'
                f'<clip><near>0.1</near><far>60</far></clip></camera></sensor>')

    link = '<link name="base_link">'
    assert text.count(link) == 1
    text = text.replace(link, link + camera('chase', '-1.1 0 2.6 0 1.08 0', 1.2, 1280, 720))
    overview = ('    <model name="video_overview"><static>true</static><link name="l">'
                + camera('overview', '5.5 -2.5 14.5 0 1.14 1.5708', 1.15, 640, 360)
                + '</link></model>\n  </world>')
    return text.replace('  </world>', overview)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render', choices=('ogre2', 'ogre'), default='ogre2')
    args = ap.parse_args()
    g.PLUGINS = world_plugins(args.render)
    g.robot_block = lambda *a, **k: manipulator_block()
    out = os.path.join(ROOT, 'worlds', 'warehouse_manipulator.sdf')
    make_labels.main()
    make_tag_textures()
    g.marker = tag_marker
    text = g.build().replace('  </world>', label_models() + '\n' + delivery_models() + '\n  </world>')
    if os.environ.get('RECORD'):
        text = video_cameras(text)
    with open(out, 'w') as f:
        f.write(text)
    print(f'Wrote {os.path.normpath(out)} (render engine: {args.render})')


if __name__ == '__main__':
    main()
