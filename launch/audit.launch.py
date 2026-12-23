"""Shelf-audit mission: warehouse + mobile manipulator + localization.

    ros2 launch my_localization audit.launch.py                  # quick (6 stops)
    ros2 launch my_localization audit.launch.py slots:=all       # all 24 slots
    ros2 launch my_localization audit.launch.py slots:=R0-N2,R1-S3
    ros2 launch my_localization audit.launch.py pose_source:=odom
    ros2 launch my_localization audit.launch.py pose_source:=ekf

The launch ends by itself when the audit is finished. Results are written to
~/loc_ws/src/my_localization/results/audit/.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler, Shutdown)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (LaunchConfiguration, PythonExpression,
                                  TextSubstitution)
from launch_ros.actions import Node

ARM_CMDS = ('lift_cmd', 'arm_yaw_cmd', 'shoulder_cmd', 'elbow_cmd',
            'wrist_cmd', 'finger_l_cmd', 'finger_r_cmd')


def generate_launch_description():
    pkg = get_package_share_directory('my_localization')
    world = os.path.join(pkg, 'worlds', 'warehouse_manipulator.sdf')

    args = [
        DeclareLaunchArgument('slots', default_value='quick'),
        DeclareLaunchArgument('deliver', default_value='false'),
        DeclareLaunchArgument('pose_source', default_value='pf'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('markers', default_value='virtual'),
    ]
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch',
            'gz_sim.launch.py')),
        launch_arguments={'gz_args': [
            PythonExpression(["'-r -s --headless-rendering ' if '",
                              LaunchConfiguration('headless'),
                              "' == 'true' else '-r '"]),
            TextSubstitution(text=world)]}.items())

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/ee_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/front_rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/arm_contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',
            '/parcel/attach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/parcel/detach@std_msgs/msg/Empty]gz.msgs.Empty',
            '/parcel/state@std_msgs/msg/String[gz.msgs.StringMsg',
            '/parcel/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        ] + [f'/{c}@std_msgs/msg/Float64]gz.msgs.Double' for c in ARM_CMDS])

    sim_time = {'use_sim_time': True}
    noisy_odom = Node(package='my_localization',
                      executable='noisy_odom_node', output='screen',
                      parameters=[sim_time])
    use_camera = PythonExpression(
        ["'", LaunchConfiguration('markers'), "' == 'camera'"])
    marker_sensor = Node(package='my_localization',
                         executable='marker_sensor_node', output='screen',
                         parameters=[sim_time],
                         condition=UnlessCondition(use_camera))
    fiducial_detector = Node(package='my_localization',
                             executable='fiducial_detector_node',
                             output='screen', parameters=[sim_time],
                             condition=IfCondition(use_camera))
    pf = Node(package='my_localization', executable='particle_filter_node',
              output='screen',
              parameters=[sim_time, {'landmark_map': 'warehouse'}])
    ekf = Node(package='my_localization', executable='ekf_node',
               output='screen',
               parameters=[sim_time, {'landmark_map': 'warehouse'}])
    safety = Node(package='my_localization', executable='safety_node',
                  output='screen', parameters=[sim_time])
    audit = Node(package='my_localization', executable='audit_node',
                 output='screen',
                 remappings=[('cmd_vel', 'cmd_vel_raw')],
                 parameters=[sim_time,
                             {'slots': LaunchConfiguration('slots'),
                              'deliver': LaunchConfiguration('deliver'),
                              'pose_source': LaunchConfiguration(
                                  'pose_source')}])
    stop = RegisterEventHandler(OnProcessExit(
        target_action=audit, on_exit=[Shutdown(reason='Audit finished')]))
    return LaunchDescription(args + [gz, bridge, noisy_odom, marker_sensor,
                                     fiducial_detector, pf, ekf, safety,
                                     audit, stop])
