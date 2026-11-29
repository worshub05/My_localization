"""Warehouse + mobile manipulator (arm, end-effector camera, RGB-D, LiDAR, IMU).

    ros2 launch my_localization manipulator.launch.py
    ros2 run my_localization manipulator_selftest_node      # second terminal

For Gazebo Harmonic (gz-sim 8) with ROS 2 Jazzy.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ARM_CMDS = ('lift_cmd', 'arm_yaw_cmd', 'shoulder_cmd', 'elbow_cmd',
            'wrist_cmd', 'finger_l_cmd', 'finger_r_cmd')


def generate_launch_description():
    pkg = get_package_share_directory('my_localization')
    world = os.path.join(pkg, 'worlds', 'warehouse_manipulator.sdf')

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch',
            'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'-r {world}'}.items())

    bridge_args = [
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
        '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
        '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
        '/ee_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/front_rgbd/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/front_rgbd/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
    ] + [f'/{c}@std_msgs/msg/Float64]gz.msgs.Double' for c in ARM_CMDS]

    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge',
                  output='screen', arguments=bridge_args)
    return LaunchDescription([gz, bridge])
