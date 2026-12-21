import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'my_localization'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='shub_2605',
    maintainer_email='worshub05@gmail.com',
    description='Warehouse order-picking robot with particle filter '
                'localization in ROS 2 / Gazebo',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'drive_node = my_localization.drive_node:main',
            'noisy_odom_node = my_localization.noisy_odom_node:main',
            'landmark_sensor_node = '
            'my_localization.landmark_sensor_node:main',
            'particle_filter_node = '
            'my_localization.particle_filter_node:main',
            'logger_node = my_localization.logger_node:main',
            'fiducial_detector_node = '
            'my_localization.fiducial_detector_node:main',
            'marker_sensor_node = '
            'my_localization.marker_sensor_node:main',
            'mission_node = my_localization.mission_node:main',
            'audit_node = my_localization.audit_node:main',
            'ekf_node = my_localization.ekf_node:main',
            'safety_node = my_localization.safety_node:main',
            'manipulator_selftest_node = '
            'my_localization.manipulator_selftest_node:main',
        ],
    },
)
