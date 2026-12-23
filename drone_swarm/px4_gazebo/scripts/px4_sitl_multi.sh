#!/usr/bin/env bash
# Spawn N (default 7) PX4 SITL x500 quadcopters in Gazebo Harmonic (swarm_arena.sdf).
# Each instance gets a unique MAVLink UDP port (14540+i), SYS_ID (i+1), and spawn pose.
set -euo pipefail

NUM_DRONES="${1:-7}"
PX4_DIR="${PX4_DIR:-/opt/PX4-Autopilot}"
WORLD_FILE="$(cd "$(dirname "$0")/.." && pwd)/worlds/swarm_arena.sdf"
MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"

if [[ "${NUM_DRONES}" -lt 5 || "${NUM_DRONES}" -gt 10 ]]; then
  echo "Usage: $0 [num_drones: 5..10]" >&2
  exit 1
fi

export GZ_SIM_RESOURCE_PATH="${MODELS_DIR}:${PX4_DIR}/Tools/simulation/gz/models:${GZ_SIM_RESOURCE_PATH:-}"
export PX4_GZ_WORLD="swarm_arena"

echo "Starting Gazebo Harmonic with ${WORLD_FILE}..."
gz sim -r "${WORLD_FILE}" &
GZ_PID=$!
sleep 4

PIDS=("${GZ_PID}")
RADIUS=12

for i in $(seq 0 $((NUM_DRONES - 1))); do
  ANGLE=$(python3 -c "import math; print(2*math.pi*${i}/${NUM_DRONES})")
  PX=$(python3 -c "import math; print(round(${RADIUS}*math.cos(${ANGLE}), 2))")
  PY=$(python3 -c "import math; print(round(${RADIUS}*math.sin(${ANGLE}), 2))")

  echo "Spawning PX4 SITL instance ${i} (MAV_SYS_ID=$((i+1)), port=$((14540+i))) at (${PX}, ${PY}, 0.3)..."
  PX4_SYS_AUTOSTART=4001 \
  PX4_GZ_MODEL=x500 \
  PX4_GZ_MODEL_POSE="${PX},${PY},0.3,0,0,0" \
  PX4_SIM_MODEL=gz_x500 \
  "${PX4_DIR}/build/px4_sitl_default/bin/px4" -i "${i}" -d &
  PIDS+=($!)
  sleep 2
done

trap 'echo "Stopping PX4 + Gazebo swarm..."; kill "${PIDS[@]}" 2>/dev/null || true' EXIT INT TERM
wait
