#!/usr/bin/env bash
# Laptop -> Sol: code + assets (no out/). Usage: hpc/sync.sh
set -euo pipefail
cd "$(dirname "$0")/.."
rsync -az --delete -e "ssh -o ControlPath=~/.ssh/sol-cm.sock" --exclude out --exclude .git --exclude '__pycache__' \
  --exclude old_ros_env_for_reference --exclude 'ros2_ws/build' --exclude 'ros2_ws/install' --exclude 'ros2_ws/log' \
  ./ xzhan742@sol.asu.edu:/scratch/xzhan742/hx5lab/repo/
