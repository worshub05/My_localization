#!/usr/bin/env bash
# Positive test: fold the arm, put a box under it, unfold into the box.
# The contact sensors must report it. No ROS launch needed.
cd "$(dirname "$0")/.." || exit 1
pkill -9 -f "gz sim" 2>/dev/null; sleep 1
gz sim -r -s --headless-rendering worlds/warehouse_manipulator.sdf >/tmp/arm_gz.log 2>&1 &
sleep 12
send() {
  for _ in 1 2 3; do
    gz topic -t "/$1" -m gz.msgs.Double -p "data: $2" >/dev/null 2>&1
  done
}
send shoulder_cmd -1.5; send elbow_cmd 2.5; send wrist_cmd -1.0
sleep 8
scripts/obstacle.sh add 0.65 0.0
timeout 12 gz topic -e -t /arm_contacts >/tmp/arm_contacts.txt &
sleep 2
send shoulder_cmd 0.0; send elbow_cmd 0.0; send wrist_cmd 0.0
sleep 11
pkill -9 -f "gz sim" 2>/dev/null
N=$(grep -c "obstacle::" /tmp/arm_contacts.txt)
echo "contact entries with the box: $N"
if [ "$N" -gt 0 ]; then echo PASS; else echo "FAIL: no contact reported"; fi
