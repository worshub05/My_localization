# Roadmap

## Done
- Particle-filter localization, aisle route planner and path follower (offline: 20/20 missions, ~4 cm stop error)
- Mobile manipulator in Gazebo Harmonic: lift, 3-joint arm, gripper, end-effector RGB camera, RGB-D, LiDAR, IMU (self-test passes)
- Arm inverse kinematics and QR shelf-audit pipeline (offline: 6/6 discrepancies, 0 false alarms)

## Next
1. **Make the audit decode labels in Gazebo.** Save a failed camera frame, find the cause (texture, lighting or camera aim), re-run the quick and full audits.
2. Detect fiducial markers from real camera images instead of the virtual marker sensor; fuse IMU, odometry and particle filter in an EKF; use the LiDAR for obstacle stop.
3. Arm collision geometry, pick-and-place with the gripper, tuned arm gains.
4. Randomized large-scale benchmark, demo video, README with real Gazebo results.

## Known limitation
The audit works in the offline simulator but has not yet decoded any label in Gazebo.
