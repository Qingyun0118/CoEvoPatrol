#!/usr/bin/env bash
# 仅为异步控制安装 ROS 2，保持训练和 Garden 环境不变。
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -d Results/vrx/ros2 ]]; then
    echo "已存在 Results/vrx/ros2，保留现有环境。"
    exit 0
fi
CONDA_PKGS_DIRS="$PWD/Results/vrx/pkgs" conda create -y --no-default-packages \
    -p "$PWD/Results/vrx/ros2" --override-channels -c conda-forge -c robostack-jazzy \
    python=3.12 ros-jazzy-rclpy ros-jazzy-sensor-msgs ros-jazzy-geometry-msgs ros-jazzy-rmw-cyclonedds-cpp
