# Warehouse Order-Picking Robot with Particle Filter Localization (ROS 2)

A differential-drive robot plans and drives pick routes through a simulated
warehouse, navigating on its own **particle filter** pose estimate built from
noisy wheel odometry and fiducial-marker detections. Ground truth is used only
for evaluation.

![Offline simulator demo: true path, particle cloud, PF estimate and drifting odometry](docs/demo.gif)

*Demo rendered with the offline simulator, which runs the same localization,
planning and control code as the ROS 2 nodes. Green rays show the markers the
camera currently detects.*

## Highlights

- **Monte Carlo localization**: a 500-particle filter with an odometry motion
  model, Gaussian range-bearing likelihood and low-variance resampling.
- **Realistic sensing**: an AprilTag-style marker camera with a 120° field of
  view, 6 m range, viewing-angle limit and **line-of-sight occlusion by racks**.
- **Realistic odometry error**: systematic calibration bias (+2% distance, +4%
  rotation) plus motion-proportional Gaussian noise.
- **Order picking**: shortest routes on an aisle graph (Dijkstra) with **exact
  pick-order optimisation** for up to 7 picks, then a pure-pursuit-style path
  follower that stops and dwells at each pick.
- **Single source of truth**: the Gazebo world is generated from the same
  Python layout used by the planner, sensor model and plots.
- **Tested without ROS**: core logic is plain Python + NumPy, with 37 unit
  tests and an offline simulator for fast, reproducible experiments.

## Results

Navigating on the particle filter estimate, the robot completed every mission
and stopped within 7 cm of each pick. Navigating on odometry alone, drift
caused it to miss picks and collide with racks in every run.

| Navigation pose | Missions completed | Stops reached | Mean stop error (m) | Max stop error (m) | PF localization RMSE (m) |
| --- | --- | --- | --- | --- | --- |
| **Particle filter** | **20/20** | **120/120** | **0.044** | **0.069** | 0.027 |
| Odometry only | 0/20 | 66/120 | 0.432 | 1.126 | 0.026 |
| True pose (controller upper bound) | 20/20 | 120/120 | 0.019 | 0.020 | 0.027 |

*20 offline missions per row (60 m route, 4 picks + packing station + dock),
from `scripts/benchmark_offline.py`. Reproduce the Gazebo runs with the
commands below.*

![Particle filter navigation vs odometry-only navigation](docs/navigation_comparison.png)

![Estimated vs ground-truth trajectory](docs/warehouse_trajectory.png)

## Architecture

```
 Gazebo (Ignition Fortress) ──/odom──────────▶ noisy_odom_node ──/noisy_odom──┐
        │                                                                     ▼
        └──/ground_truth──▶ marker_sensor_node ──/landmark_obs──▶ particle_filter_node
                                                                              │ /pf_pose
                     /cmd_vel ◀── mission_node ◀──────────────────────────────┘
                                       │ /mission_status
              logger_node ◀────────────┘   (+ all poses, for evaluation only)
```

| Node | Role |
| --- | --- |
| `noisy_odom_node` | Adds systematic and random error to Gazebo's wheel odometry |
| `marker_sensor_node` | Detects visible fiducial markers (FOV, range, angle, occlusion) with noise |
| `particle_filter_node` | Monte Carlo localization from odometry + marker detections |
| `mission_node` | Plans the pick route and drives it on the estimated pose |
| `logger_node` | Logs true / odometry / PF poses and mission events to CSV |

Core modules (no ROS): `warehouse.py` (layout, planner, sensor geometry),
`pf_core.py`, `motion.py`, `controller.py`.

## Warehouse layout

Three 8 m racks with 1.5 m aisles, a dock at the origin and a packing station
on the east side. 46 fiducial markers sit on rack faces, rack ends and walls.
Pick slots are named `R<rack>-<face><bay>`, for example `R1-N3` is rack 1,
north face, bay 3.

## Run it

Requirements: Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress (`ros_gz_sim`,
`ros_gz_bridge`), `python3-numpy`, `python3-matplotlib`.

```bash
cd ~/loc_ws
colcon build --packages-select my_localization
source install/setup.bash

# Warehouse mission, navigating on the particle filter (stops by itself)
ros2 launch my_localization warehouse.launch.py

# Same mission navigating on odometry only, for comparison
ros2 launch my_localization warehouse.launch.py pose_source:=odom

# Your own pick list
ros2 launch my_localization warehouse.launch.py orders:=R0-N1,R2-S4,R1-S2
```

Plot a run (logs are in `results/warehouse/<pose_source>/`):

```bash
cd ~/loc_ws/src/my_localization
python3 scripts/plot_warehouse.py results/warehouse/pf --compare results/warehouse/odom
```

Without ROS or Gazebo:

```bash
python3 scripts/offline_sim.py                      # one mission
python3 scripts/offline_sim.py --gif docs/demo.gif  # animated demo
python3 scripts/benchmark_offline.py --runs 20      # results table
python3 -m pytest test/test_warehouse_core.py -v    # unit tests
python3 scripts/generate_warehouse_world.py         # rebuild the Gazebo world
```

## Repository structure

```
my_localization/     ROS 2 nodes and core modules
launch/              warehouse.launch.py, sim.launch.py (original assignment)
worlds/              warehouse_world.sdf (generated), landmark_world.sdf
scripts/             offline simulator, benchmark, plotting, world generator
test/                unit tests
docs/                README figures and demo
results/             logged runs and metrics
report/              original assignment report
```

## Origin

This project grew out of *Intelligent Robotics Assignment 1* (University of
Birmingham), a particle filter tracking a robot around 8 landmarks. That
version is preserved: `ros2 launch my_localization sim.launch.py`, with its
results in `results/` and its report in `report/report.pdf`.

## Mobile manipulator and shelf audit (work in progress)

A second robot extends the warehouse project: a differential-drive base with a
lift, a 3-joint arm, a gripper and an end-effector RGB camera, plus a front
RGB-D camera, 2D LiDAR and IMU (ROS 2 Jazzy, Gazebo Harmonic).

- `manipulator.launch.py` + `manipulator_selftest_node`: drives the base, moves
  every arm joint and checks all sensors stream. Verified in Gazebo: all checks
  pass (base, 7 joints, camera, RGB-D, LiDAR, IMU).
- `audit.launch.py`: tours the aisles on the particle-filter pose, aims the arm
  at each shelf label with inverse kinematics, decodes QR labels and compares
  them with the expected stock. In an offline simulator with a synthetic camera
  it found 6/6 planted discrepancies with 0 false alarms and ~2 cm stop error.
  **Not yet working in Gazebo:** the end-effector camera did not decode any
  label there, so the audit result is currently simulation-only.

Generate the world with `python3 scripts/generate_manipulator_world.py`.

## Gazebo audit result (ROS 2 Jazzy, Gazebo Harmonic)

Quick audit of 6 slots, navigating on the particle-filter pose: **6/6 discrepancies found,
0 false alarms, 253 s simulated.** QR labels are decoded from real rendered end-effector
camera frames (OpenCV). Evidence is in `results/gazebo_audit/` (summary, CSV, JSON, frames).

Run it:

```bash
# kill leftovers first; stale gz/ros processes give wrong poses and failed scans
pkill -f "gz sim"; pkill -f ros_gz_bridge; pkill -f audit_node; ros2 daemon stop
python3 scripts/make_labels.py && python3 scripts/generate_manipulator_world.py
ros2 launch my_localization audit.launch.py headless:=true   # omit headless to see the GUI
```

### Full 24-slot audit: particle filter vs odometry only

| Pose source | Discrepancies found | False alarms | Labels read |
|---|---|---|---|
| Particle filter | 6 / 6 | 0 | 45 / 45 |
| Odometry only | 3 / 6 | 40 | 2 / 45 |

Same robot, route and camera; only the pose source differs. Without localization the camera
is aimed at the wrong place and almost nothing is read. Evidence: `results/gazebo_audit/`.

## Camera-based markers (Day 4)

The particle filter can take its landmark observations from the robot's own
front RGB camera instead of the simulator's virtual marker sensor
(`markers:=camera`). Each of the 46 landmarks is an ArUco 4x4 tag. The
detector finds the tags, runs planar PnP (IPPE_SQUARE) on the corners and
publishes range and bearing on `/landmark_obs`, the same message the virtual
sensor used. Tags beyond 5 m are ignored, because they are under about 25 px
wide and give noisy range. It works on OpenCV 4.6 and 4.7 or newer.

| Run (Gazebo, 24 slots) | Found | False alarms | Labels read | Duration |
|---|---|---|---|---|
| PF, virtual markers | 6/6 | 0 | 45/45 | 517 s |
| PF, camera markers | 6/6 | 0 | 45/45 | 528 s |
| Odometry only | 3/6 | 40 | 2/45 | 1100 s* |

*Odometry-only duration is inflated by retries; compare reads and false alarms.

Results are in `results/gazebo_audit/camera_full` and `camera_quick`.

## EKF sensor fusion (Day 6)

`ekf_node` is a second localizer next to the particle filter. It fuses wheel
odometry (distance driven), the IMU gyro (turn rate) and the fiducial-marker
detections in an extended Kalman filter. The state is x, y, heading and the
**gyro bias**, which the filter learns from the markers and from the moments
the robot stands still. A chi-square gate drops bad detections. The filter is in
`my_localization/ekf_core.py` (no ROS), the node in `ekf_node.py`.
Navigate on it with `pose_source:=ekf`; the particle filter keeps running.

Offline benchmark (`python3 scripts/benchmark_ekf.py --runs 10`): every row sees
the same simulated missions (noisy odometry, a gyro with a 3 mrad/s bias and
5 mrad/s noise, 5 Hz markers). Position RMSE in metres:

| Estimator | Markers always available | Two 30 s marker outages |
|---|---|---|
| Odometry only | 1.504 | 1.504 |
| Gyro + odometry, no corrections | 2.451 | 2.451 |
| Particle filter, 500 particles | 0.027 | 0.151 |
| EKF, odometry + markers | 0.028 | 0.141 |
| EKF, odometry + gyro + markers | 0.031 | 0.038 |

What this shows: with markers in view all three filters are equally accurate
(about 3 cm). The gyro pays off when markers disappear: the EKF with a learned
bias stays at 4 cm where the others reach 14 to 15 cm. A raw gyro without bias
estimation is worse than odometry, which is why the bias is part of the state.
The simulated gyro bias and the filter noise values are my own choices, tuned
in this simulation, so the margin on real hardware will differ. Compute is not a
difference at this size: both filters take well under 0.1 ms per 30 Hz step.

### EKF in Gazebo

Quick audit (6 slots, camera markers) navigating on `/ekf_pose`: **6/6 discrepancies found,
0 false alarms, 290 s simulated.** About 2,500 marker detections fused, none rejected, gyro bias
estimate steady at 3.6 to 4.0 mrad/s. Against ground truth the EKF averaged 3.8 cm position error
and the particle filter 4.2 cm on the same run. Evidence: `results/gazebo_audit/ekf_quick/`.
A first attempt with an earlier version of the filter lost the robot (5/6, 3 false alarms); the fix
was to learn the gyro bias only while standing still, widen the noise on delayed detections and
re-localise from the tags when every marker is rejected.

## Obstacle stop (Day 7)

`safety_node` sits between the mission and the wheels. It slows the robot when the 2D LiDAR sees
something in the corridor ahead, stops it about 30 cm short and resumes when the path is clear.
Without a recent scan it does not drive forward. It waits and does not plan around the obstacle.

In Gazebo (quick audit on the EKF) a box dropped in the route stopped the robot 0.29 m away; it
resumed after the box was removed (85 s wait) and finished 6/6 with 0 false alarms.
Try it with `scripts/obstacle.sh add` and `scripts/obstacle.sh remove`.
Evidence: `results/gazebo_audit/obstacle/`.

## Obstacle stop (Day 7)

`safety_node` sits between the mission and the wheels. It slows the robot when the 2D LiDAR sees
something in the corridor ahead, stops it about 30 cm short and resumes when the path is clear.
Without a recent scan it does not drive forward. It waits and does not plan around the obstacle.

In Gazebo (quick audit on the EKF) a box dropped in the route stopped the robot 0.29 m away; it
resumed after the box was removed (85 s wait) and finished 6/6 with 0 false alarms.
Try it with `scripts/obstacle.sh add` and `scripts/obstacle.sh remove`.
Evidence: `results/gazebo_audit/obstacle/`.

## Full audit on the EKF

All 24 slots, camera markers, navigating on `/ekf_pose` with the obstacle stop running:
**6/6 discrepancies found, 0 false alarms, no false obstacle stops, 481 s simulated.**
Evidence: `results/gazebo_audit/ekf_full/`.

## Arm collision and contact sensing (Day 9)

The lift carriage, arm links, end effector and fingers have collision boxes and contact sensors;
`safety_node` logs `ARM CONTACT` for any touch. `scripts/arm_contact_test.sh` lowers the arm onto
a box to show that the sensors fire. The quick audit on the EKF then ran with no arm contacts
(6/6, 0 false alarms, 288 s), and `test/test_arm_clearance.py` checks offline that the planned
moves of the full audit stay more than 15 cm from racks and walls.
Contact between the arm and the robot's own body is not detected.
Evidence: `results/gazebo_audit/arm_contact/`.

## Arm gain tuning (Day 10)

The arm sagged because Gazebo limits a joint controller's integral term to 1 N·m unless `i_max` is
set. The gains were retuned on a MuJoCo copy of the arm (with a constant holding force on the lift),
and each link's mass was moved from its joint to its middle. The mission now takes a second
correction move only if a joint is still more than 0.01 (rad or m) off.

In Gazebo the quick audit went from 288 s to 266 s, with no second moves in 15 looks, a worst joint
error of 0.006 and no arm contacts (6/6, 0 false alarms). Evidence: `results/gazebo_audit/arm_tuned/`.

Parcel delivery (`deliver:=true`): the gripper holds the parcel with a simulated detachable joint, not friction.

## Benchmark (Gazebo, headless)

10 runs, each with a random shelf layout (3 wrong items, 3 missing labels) and
its own odometry noise seed: `scripts/benchmark_gazebo.sh 1 10`.
Results: [results/benchmark/summary.md](results/benchmark/summary.md).

- Discrepancies found: 60/60, 0 false alarms
- Parcels placed: 10/10, placement error 0.003 to 0.015 m
- Simulation only; odometry noise is added in software.

An earlier version dropped the parcel in 2 of 5 runs: the place target computed
on arrival was several centimetres off. The robot now waits, then aims again
once the arm is over the table. The 10 runs above use the fixed code.

![Benchmark plots](results/benchmark/benchmark.png)

![Benchmark plots](results/benchmark/benchmark.png)
