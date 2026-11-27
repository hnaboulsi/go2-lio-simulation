#!/usr/bin/env bash
# Fetch the third-party sim assets into third_party/ (not in git), at pinned commits.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO" && mkdir -p third_party && cd third_party
MENAGERIE=0059d4335f8156206f63a35662313385f7ad6d74      # google-deepmind/mujoco_menagerie (unitree_go2 only)
RL_SAR=376d42c9b128f963ab08579762d5a216a976ce39         # fan-ziqi/rl_sar, policy/go2/robot_lab (Apache-2.0)
if [ ! -d mujoco_menagerie ]; then
  git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
  git -C mujoco_menagerie sparse-checkout set unitree_go2
fi
git -C mujoco_menagerie checkout -q $MENAGERIE
mkdir -p rl_sar_go2_robot_lab
for f in robot_lab/policy.pt robot_lab/config.yaml base.yaml; do
  curl -fsSL https://raw.githubusercontent.com/fan-ziqi/rl_sar/$RL_SAR/policy/go2/$f -o rl_sar_go2_robot_lab/$(basename $f)
done
echo "rl_sar $RL_SAR policy/go2/robot_lab (Apache-2.0)" > rl_sar_go2_robot_lab/SOURCE.txt
echo "9f14cb95e74ac9e5e30954da0fc0c33eaa41e337852ebed19fcee869279ade0b  rl_sar_go2_robot_lab/policy.pt" | sha256sum -c
