#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <jetson_user@jetson_ip> [robot_name]"
  exit 1
fi

TARGET_HOST="$1"
ROBOT_NAME="${2:-amr_01}"
REMOTE_DIR="/opt/amr_fleet_ws"

echo "[1/4] Syncing AMR workspace to ${TARGET_HOST}:${REMOTE_DIR}..."
ssh "${TARGET_HOST}" "sudo mkdir -p ${REMOTE_DIR} && sudo chown -R \$USER:\$USER ${REMOTE_DIR}"
rsync -avz --delete \
  --exclude '.git' --exclude 'build' --exclude 'install' --exclude 'log' --exclude '.pio' \
  ./ "${TARGET_HOST}:${REMOTE_DIR}/"

echo "[2/4] Installing udev rules for RPLIDAR and micro-ROS MCU..."
ssh "${TARGET_HOST}" "sudo cp ${REMOTE_DIR}/deploy/jetson_orin_nano/99-amr-hardware.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger"

echo "[3/4] Building Jetson ARM64 ROS 2 Jazzy Docker image..."
ssh "${TARGET_HOST}" "cd ${REMOTE_DIR} && docker build -f docker/Dockerfile.jetson -t amr-fleet:jetson-jazzy ."

echo "[4/4] Installing systemd unit and starting ${ROBOT_NAME}..."
ssh "${TARGET_HOST}" "sudo cp ${REMOTE_DIR}/deploy/jetson_orin_nano/amr-stack.service /etc/systemd/system/ && sudo sed -i 's/ROBOT_NAME=amr_01/ROBOT_NAME=${ROBOT_NAME}/' /etc/systemd/system/amr-stack.service && sudo systemctl daemon-reload && sudo systemctl enable amr-stack.service && sudo systemctl restart amr-stack.service"

echo "Deployment complete. Check logs with: ssh ${TARGET_HOST} 'journalctl -u amr-stack -f'"
