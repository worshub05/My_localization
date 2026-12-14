#!/bin/bash
# usage: ~/run_audit.sh <log-name> [launch args...]   e.g. ~/run_audit.sh fail3 slots:=R0-S3,R1-S2,R1-N4
name=$1; shift
pkill -9 -f "gz sim"; pkill -9 -f gz_tools_vendor; pkill -9 -f ros_gz_bridge
pkill -f audit_node; pkill -f noisy_odom_node; pkill -f marker_sensor_node; pkill -f particle_filter_node
ros2 daemon stop >/dev/null 2>&1
sleep 4
left=$(ps aux | grep -E "gz|ruby|audit_node|particle_filter|noisy_odom|marker_sensor|ros_gz" | grep -v grep | grep -v run_audit | wc -l)
if [ "$left" != "0" ]; then echo "STOP: $left leftover processes still running:"; ps aux | grep -E "gz|ruby|audit_node|particle_filter|noisy_odom|marker_sensor|ros_gz" | grep -v grep | cut -c1-140; exit 1; fi
cd ~/loc_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
rm -rf src/my_localization/results/audit
ros2 launch my_localization audit.launch.py headless:=true "$@" 2>&1 | tee ~/audit_$name.log
