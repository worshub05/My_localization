#!/usr/bin/env bash
# Repeat the whole mission headless with a random layout and odometry noise
# per seed.   usage: scripts/benchmark_gazebo.sh FIRST LAST
cd "$(dirname "$0")/.." || exit 1
first=${1:-1}; last=${2:-10}
out=results/benchmark; mkdir -p $out
if [ -n "$(git status --porcelain worlds)" ]; then
  echo "STOP: worlds/ has uncommitted changes"; exit 1
fi
build() {
  python3 scripts/generate_manipulator_world.py >/dev/null &&
    (cd ~/loc_ws && colcon build --packages-select my_localization >/dev/null)
}
restore() {
  unset AUDIT_SEED
  git checkout -q -- worlds && git clean -qf worlds/textures && build
  echo "default world restored"
}
source /opt/ros/jazzy/setup.bash
trap restore EXIT
trap 'exit 130' INT TERM
for seed in $(seq "$first" "$last"); do
  [ -f $out/seed$seed.json ] && { echo "seed $seed already done"; continue; }
  export AUDIT_SEED=$seed
  build || { echo "STOP: build failed"; exit 1; }
  echo "=== seed $seed started $(date +%H:%M)"
  bash scripts/run_audit.sh bench$seed deliver:=true markers:=camera pose_source:=ekf \
    >/dev/null 2>&1
  if [ -f results/audit/audit.json ]; then
    cp results/audit/audit.json $out/seed$seed.json
    grep -c "ARM CONTACT" ~/audit_bench$seed.log > $out/seed$seed.contacts
    grep -E "Delivery: finished|Audit (complete|stopped)" ~/audit_bench$seed.log |
      sed 's/.*\[audit_node\]: //'
  else
    echo "seed $seed: no result, see ~/audit_bench$seed.log"
  fi
done
python3 scripts/summarise_benchmark.py
