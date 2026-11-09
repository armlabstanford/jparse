#!/usr/bin/env bash
# Wrapper run inside the container — launches the interactive demo.
set -euo pipefail
export DISPLAY="${DISPLAY:-:1}"
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
exec python3 /opt/interactive_demo.py "$@"
