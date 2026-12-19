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
