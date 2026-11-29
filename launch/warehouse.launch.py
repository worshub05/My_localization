"""Warehouse order-picking robot with particle filter localization.

    ros2 launch my_localization warehouse.launch.py
    ros2 launch my_localization warehouse.launch.py pose_source:=odom
    ros2 launch my_localization warehouse.launch.py orders:=R0-N1,R2-S4

The launch shuts down by itself when the mission finishes. Logs go to
results/warehouse/<pose_source>/.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('my_localization')
    world = os.path.join(pkg, 'worlds', 'warehouse_world.sdf')
    pose_source = LaunchConfiguration('pose_source')
    orders = LaunchConfiguration('orders')

    args = [
        DeclareLaunchArgument(
            'pose_source', default_value='pf',
            description="Pose used for navigation: 'pf' or 'odom'"),
        DeclareLaunchArgument(
            'orders', default_value='R0-S2,R1-S3,R2-S1,R2-N4',
            description='Comma-separated pick slots, e.g. R0-S2,R1-N3'),
    ]

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch',
            'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'-r {world}'}.items())

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        ])

    sim_time = {'use_sim_time': True}

    noisy_odom = Node(
        package='my_localization', executable='noisy_odom_node',
        output='screen', parameters=[sim_time])

    marker_sensor = Node(
        package='my_localization', executable='marker_sensor_node',
        output='screen', parameters=[sim_time])

    particle_filter = Node(
        package='my_localization', executable='particle_filter_node',
        output='screen',
        parameters=[sim_time, {'landmark_map': 'warehouse'}])

    logger = Node(
        package='my_localization', executable='logger_node',
        output='screen',
        parameters=[sim_time, {
            'output_file': '~/loc_ws/src/my_localization/results/'
                           'warehouse/trajectory_log.csv',
            'run_tag': pose_source}])

    mission = Node(
        package='my_localization', executable='mission_node',
        output='screen',
        parameters=[sim_time, {'pose_source': pose_source,
                               'orders': orders}])

    stop_when_done = RegisterEventHandler(OnProcessExit(
        target_action=mission,
        on_exit=[Shutdown(reason='Warehouse mission finished')]))

    return LaunchDescription(args + [gz, bridge, noisy_odom, marker_sensor,
                                     particle_filter, logger, mission,
                                     stop_when_done])
