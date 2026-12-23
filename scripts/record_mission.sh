#!/usr/bin/env bash
# Run the whole mission headless and save it as results/video/mission.mp4.
cd "$(dirname "$0")/.." || exit 1
if [ -n "$(git status --porcelain worlds)" ]; then
  echo "STOP: worlds/ has uncommitted changes"; exit 1
fi
build() {
  python3 scripts/generate_manipulator_world.py >/dev/null &&
    (cd ~/loc_ws && colcon build --packages-select my_localization >/dev/null)
}
restore() {
  pkill -f video_bridge; pkill -f record_video.py
  unset RECORD
  git checkout -q -- worlds && git clean -qf worlds/textures && build
  echo "default world restored"
}
source /opt/ros/jazzy/setup.bash
trap restore EXIT
trap 'exit 130' INT TERM
export RECORD=1
build || { echo "STOP: build failed"; exit 1; }
source ~/loc_ws/install/setup.bash
python3 scripts/record_video.py &
recorder=$!
# started late: run_audit.sh first kills any bridge that is already running
(sleep 15; exec ros2 run ros_gz_bridge parameter_bridge \
  '/chase/image@sensor_msgs/msg/Image[gz.msgs.Image' \
  '/overview/image@sensor_msgs/msg/Image[gz.msgs.Image' \
  --ros-args -r __node:=video_bridge >/dev/null 2>&1) &
echo "=== recording started $(date +%H:%M)"
bash scripts/run_audit.sh record deliver:=true markers:=camera pose_source:=ekf >/dev/null 2>&1
for _ in $(seq 60); do kill -0 $recorder 2>/dev/null || break; sleep 1; done
kill -TERM $recorder 2>/dev/null; wait $recorder 2>/dev/null
grep -E "Delivery: finished|Audit (complete|stopped)" ~/audit_record.log |
  sed 's/.*\[audit_node\]: //'
if command -v ffmpeg >/dev/null; then
  ffmpeg -loglevel error -y -i results/video/mission_raw.mp4 -c:v libx264 \
    -pix_fmt yuv420p results/video/mission.mp4 && echo "Saved results/video/mission.mp4"
else
  echo "ffmpeg not installed: sudo apt install ffmpeg"
fi
