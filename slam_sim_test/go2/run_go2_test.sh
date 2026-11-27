#!/usr/bin/env bash
# End-to-end FAST-LIO test on the walking Go2 sim, using the REAL-robot config (config/go2_fastlio.yaml) unchanged:
# the sim publishes the real topic names (/utlidar/cloud, /utlidar/imu), so no remap is needed.
# Usage: slam_sim_test/go2/run_go2_test.sh   (writes into slam_sim_test/go2/; map cloud bag -> results/, not git)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$DIR/../.." && pwd)"
source "$REPO/setup.sh"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=74          # keep DDS traffic on this machine, own domain
[ -f "$REPO/third_party/rl_sar_go2_robot_lab/policy.pt" ] || "$DIR/fetch_assets.sh"
MAPBAG="$REPO/results/go2_sim_map_cloud_$(date -u +%Y%m%dT%H%M%SZ)"
rm -rf "$DIR/bag" "$DIR/logs"; mkdir -p "$DIR/logs"

LAUNCH=(ros2 launch fast_lio mapping.launch.py config_path:="$REPO/config" config_file:=go2_fastlio.yaml use_sim_time:=true rviz:=false)
RECORD=(ros2 bag record -o "$DIR/bag" --compression-mode file --compression-format zstd
        /utlidar/cloud /utlidar/imu /sim/ground_truth /tf /tf_static /Odometry /clock)
RECMAP=(ros2 bag record -o "$MAPBAG" /cloud_registered)
SIM=(python "$DIR/sim_go2.py")
{ echo "# exact commands run by slam_sim_test/go2/run_go2_test.sh (after: source setup.sh; ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=74)"
  echo "${LAUNCH[*]}"; echo "${RECORD[*]}"; echo "${RECMAP[*]}"; echo "${SIM[*]}"
  echo "python $DIR/evaluate_go2.py $MAPBAG"
  echo "# repo $(git -C "$REPO" rev-parse HEAD)$(git -C "$REPO" diff --quiet HEAD || echo ' (uncommitted changes)')"
  git -C "$REPO" submodule status --recursive | sed 's/^/# /'
  echo "# menagerie $(git -C "$REPO/third_party/mujoco_menagerie" rev-parse HEAD); $(cat "$REPO/third_party/rl_sar_go2_robot_lab/SOURCE.txt")"; } > "$DIR/commands.txt"
cp "$REPO/config/go2_fastlio.yaml" "$DIR/fastlio_config_used.yaml"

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
python "$DIR/evaluate_go2.py" "$MAPBAG" 2>&1 | tee "$DIR/logs/evaluate.log"
