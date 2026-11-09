#!/usr/bin/env bash
# Launch the J-PARSE + MuJoCo + VNC container.
#
#   ./run.sh           — start container, expose noVNC on :6080
#   ./run.sh build     — (re)build the image first
#   ./run.sh stop      — stop+remove the container
#
# noVNC URL: http://localhost:6080  (password "ubuntu" if prompted)
# Inside the desktop: double-click a MuJoCo icon or run `run_panda`.

set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="jparse-mujoco:latest"
NAME="jparse_mujoco_vnc"
PORT="${PORT:-6080}"
JPARSE_REPO="${JPARSE_REPO:-$(cd "$HERE/../.." && pwd)}"  # this repo, mounted as the ROS workspace src

case "${1:-run}" in
    build)
        cd "$HERE" && docker build -t "$IMAGE" .
        ;;
    stop)
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        echo "stopped"
        ;;
    run)
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        docker run -d --name "$NAME" \
            --privileged \
            -p "${PORT}:80" \
            --shm-size=512m \
            -v "${JPARSE_REPO}:/home/ubuntu/Desktop/jparse_ws/src" \
            "$IMAGE"
        echo
        echo "noVNC:    http://localhost:${PORT}"
        echo "Container: ${NAME}"
        echo "Inside the desktop: double-click a MuJoCo icon or"
        echo "open a terminal and run:  run_panda"
        ;;
    *)
        echo "usage: $0 [build|run|stop]" >&2; exit 2 ;;
esac
