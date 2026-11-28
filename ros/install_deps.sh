#!/bin/bash
# Installs what the ROS 2 packages need, on a ROS 2 Jazzy image (Ubuntu 24.04).
# Used by ros/Dockerfile and by CI. Run as root from the repository root.
#
# ROS and system dependencies come from the package.xml files, through rosdep.
# livedetect itself and onnxruntime have no Ubuntu package and come from pip;
# --no-deps keeps pip from replacing Ubuntu's numpy and OpenCV with wheels that
# cv_bridge was not built against.
set -euo pipefail
apt-get update
rosdep update --rosdistro "$ROS_DISTRO"
rosdep install --from-paths ros --ignore-src -y
apt-get install -y --no-install-recommends python3-pip
pip install --no-cache-dir --break-system-packages onnxruntime
pip install --no-cache-dir --break-system-packages --no-deps .
rm -rf /var/lib/apt/lists/*
