#!/usr/bin/env bash
# Starts our perception stack on the Jetson (jetson.launch.py) with the ROS 2 / ZED setup that
# setup_jetson.sh found. Changes nothing on the Jetson; Ctrl+C stops it.
#
#   ./run_jetson.sh                         # uses the ZED if it is running, else starts it
#   ./run_jetson.sh show_window:=false      # any jetson.launch.py option goes after it
set -eo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
CONFIG="$HERE/.vgs_config"
[ -f "$CONFIG" ] || { echo "Run 'bash setup_jetson.sh' once first."; exit 1; }
# shellcheck disable=SC1090
source "$CONFIG"
# shellcheck disable=SC1090
source "$ROS_SETUP"
# shellcheck disable=SC1090
[ -n "$ZED_SETUP" ] && [ -f "$ZED_SETUP" ] && source "$ZED_SETUP"
# shellcheck disable=SC1090
[ -n "$EXTRA_SETUP" ] && [ -f "$EXTRA_SETUP" ] && source "$EXTRA_SETUP"
export VGS_VENV
exec ros2 launch "$HERE/jetson.launch.py" camera_model:="$ZED_MODEL" "$@"
