#!/usr/bin/env bash
set -euo pipefail

# Build and verify both the core C++20 suite and the ROS 2 Jazzy ros2_control plugin
# inside an Ubuntu 24.04 + ROS 2 Jazzy container.
if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker CLI not found on this host."
  exit 1
fi

docker build -f docker/Dockerfile.jazzy -t tactile-rt-assembly:jazzy .
echo "Verified Ubuntu 24.04 + ROS 2 Jazzy build of tactile_assembly_ros2."
