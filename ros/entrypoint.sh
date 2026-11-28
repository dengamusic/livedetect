#!/bin/bash
# Runs any command with ROS 2 and the livedetect workspace sourced:
#   docker compose -f ros/compose.yaml exec ros /app/ros/entrypoint.sh ros2 topic list
set -e
source "/opt/ros/$ROS_DISTRO/setup.bash"
source /ws/install/setup.bash
exec "$@"
