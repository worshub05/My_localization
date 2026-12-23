# Warehouse Mobile Manipulator (ROS 2 + Gazebo)

A simulated robot that audits warehouse shelves, reports wrong and missing
items, then picks up a parcel and delivers it to the packing station. It
navigates on its own estimate of where it is. Ground truth is used only to
score the results.

![Benchmark plots](results/benchmark/benchmark.png)

## Results (Gazebo, 10 randomised runs)

Each run has its own shelf layout (3 wrong items, 3 missing labels) and
odometry noise. Full table: [results/benchmark/summary.md](results/benchmark/summary.md).

| Measure | Result |
|---|---|
| Shelf discrepancies found | 60 / 60 |
| False alarms | 0 |
| Parcels placed (within 10 cm) | 10 / 10 |
| Placement error | 3 to 15 mm |
| Arm collisions | 0 |

**A failure the benchmark found.** An earlier version dropped the parcel in 2 of
5 runs. The position log showed it was already near the table edge before
release: the place target computed on arrival was 8 to 10 cm off by the time the
arm was over the table. The robot now waits, then aims again from above the
table. The 10 runs above use the fixed code.

## The robot

Differential-drive base, lift, 4-joint arm, gripper, arm-mounted RGB camera,
front RGB-D camera, 2D LiDAR and IMU.

| Part | Approach |
|---|---|
| Localization | EKF fusing wheel odometry, gyro and ArUco markers; particle filter alongside |
| Navigation | Dijkstra on an aisle graph and a path follower |
| Shelf audit | Inverse kinematics to aim the arm camera, QR decoding with OpenCV |
| Pick and place | Parcel located by the arm camera (ArUco + PnP) |
| Safety | LiDAR slow and stop zone, contact sensors on the arm |

## Other measurements

- All 24 shelf slots: 6/6 discrepancies, 0 false alarms, 481 s simulated.
- Particle filter vs odometry only, 24 slots: 45/45 labels read vs 2/45.
- Obstacle test: a box dropped on the route stopped the robot 0.29 m short; it
  resumed once the box was removed.
- Offline, with two 30 s marker outages: position RMSE 0.038 m with the EKF and
  gyro, 0.141 to 0.151 m without the gyro.

## Run it

ROS 2 Jazzy, Gazebo Harmonic, `python3-opencv`, `python3-qrcode`. The package
must be at `~/loc_ws/src/my_localization`.

```bash
cd ~/loc_ws && colcon build --packages-select my_localization && source install/setup.bash

# audit, then parcel delivery, without the Gazebo window
ros2 launch my_localization audit.launch.py headless:=true deliver:=true \
  markers:=camera pose_source:=ekf
```

From the package folder:

```bash
scripts/benchmark_gazebo.sh 1 10      # the 10-run benchmark
python3 scripts/plot_benchmark.py     # the plots
scripts/record_mission.sh             # save a mission video (needs ffmpeg)
python3 -m pytest test --ignore=test/test_flake8.py \
  --ignore=test/test_pep257.py --ignore=test/test_copyright.py    # tests
```

## Limits

- Simulation only. Odometry noise and gyro bias are added in software.
- The gripper holds the parcel with a simulated detachable joint, not friction.
- The obstacle stop waits; it does not plan around the obstacle.
- Contact between the arm and the robot's own body is not detected.

## More

[Development log](docs/DEVELOPMENT.md): each stage with its measurements.

This project grew out of *Intelligent Robotics Assignment 1* (University of
Birmingham), a particle filter tracking a robot around 8 landmarks. That version
still runs with `ros2 launch my_localization sim.launch.py`; its report is in
`report/report.pdf`.
