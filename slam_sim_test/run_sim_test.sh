#!/usr/bin/env bash
# End-to-end FAST-LIO sim test: FAST-LIO live on MuJoCo topics, record, evaluate.
# Usage: slam_sim_test/run_sim_test.sh      (writes into slam_sim_test/; map cloud bag goes to results/, not git)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$DIR")"
source "$REPO/setup.sh"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=73          # keep DDS traffic on this machine, own domain
MAPBAG="$REPO/results/sim_map_cloud_$(date -u +%Y%m%dT%H%M%SZ)"
rm -rf "$DIR/bag" "$DIR/logs"; mkdir -p "$DIR/logs"

LAUNCH=(ros2 launch fast_lio mapping.launch.py config_path:="$DIR" config_file:=fastlio_sim.yaml use_sim_time:=true rviz:=false)
RECORD=(ros2 bag record -o "$DIR/bag" --compression-mode file --compression-format zstd
        /sim/lidar/points /sim/imu /sim/ground_truth /tf /tf_static /Odometry /clock)
RECMAP=(ros2 bag record -o "$MAPBAG" /cloud_registered)
SIM=(python "$DIR/sim_node.py")
{ echo "# exact commands run by slam_sim_test/run_sim_test.sh (after: source setup.sh; ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=73)"
  echo "${LAUNCH[*]}"; echo "${RECORD[*]}"; echo "${RECMAP[*]}"; echo "${SIM[*]}"
  echo "python $DIR/evaluate_sim.py $MAPBAG"
  echo "# repo $(git -C "$REPO" rev-parse HEAD)$(git -C "$REPO" diff --quiet HEAD || echo ' (uncommitted changes)')"
  git -C "$REPO" submodule status --recursive | sed 's/^/# /'; } > "$DIR/commands.txt"

setsid "${LAUNCH[@]}" > "$DIR/logs/fastlio.log" 2>&1 &
LIO=$!
"${RECORD[@]}" > "$DIR/logs/record.log" 2>&1 &
REC=$!
"${RECMAP[@]}" > "$DIR/logs/record_map.log" 2>&1 &
RECM=$!
sleep 4
"${SIM[@]}" > "$DIR/logs/sim.log" 2>&1
sleep 3
kill -INT $REC $RECM; sleep 3
kill -TERM -- -$LIO
sleep 2; pkill -TERM -s $LIO -x fastlio_mapping
wait
python "$DIR/evaluate_sim.py" "$MAPBAG" 2>&1 | tee "$DIR/logs/evaluate.log"
