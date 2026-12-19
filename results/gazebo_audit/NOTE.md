# Gazebo audit results (ROS 2 Jazzy, Gazebo Harmonic), clean runs

| Run | Pose source | Discrepancies found | False alarms | Labels read |
|---|---|---|---|---|
| 24 slots (`full_pf/`) | particle filter | 6/6 | 0 | 45/45 |
| 24 slots (`full_odom/`) | odometry only | 3/6 | 40 | 2/45 |

- Runs made with `scripts/run_audit.sh`, which kills leftover Gazebo/ROS processes first
  (stale processes corrupt poses).
- When a label is out of arm reach or unreadable, the base stows the arm, turns to face the
  rack and retries once. This removed the false alarms seen in earlier full runs.
- Odometry duration is inflated by the retries; compare reads and false alarms, not time.
