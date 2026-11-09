#!/usr/bin/env bash
# Launches the circle-tracking trajectory demo.
set -euo pipefail
export DISPLAY="${DISPLAY:-:1}"
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
exec python3 /opt/circle_traj.py "$@"
