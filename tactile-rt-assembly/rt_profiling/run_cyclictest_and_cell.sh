#!/usr/bin/env bash
set -euo pipefail

# Profile 1 kHz PREEMPT_RT wakeup jitter with cyclictest + tactile_rt_cell.
# Usage: sudo ./rt_profiling/run_cyclictest_and_cell.sh [CYCLES] [CORE]

CYCLES="${1:-100000}"
CORE="${2:-2}"
OUT_DIR="rt_profiling/results"
mkdir -p "$OUT_DIR"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: cyclictest requires Linux PREEMPT_RT. On macOS, run:"
  echo "  ./build/tactile_rt_cell --cycles 5000 --csv $OUT_DIR/macos_cycles.csv --hist $OUT_DIR/macos_hist.csv"
  exit 1
fi

if ! command -v cyclictest >/dev/null 2>&1; then
  echo "ERROR: cyclictest not found. Install rt-tests (e.g. sudo apt-get install rt-tests)."
  exit 1
fi

STRESS_PID=""
if command -v stress-ng >/dev/null 2>&1; then
  echo "Starting background stress-ng load on non-RT cores (CPU + VM + IO)..."
  taskset -c 0,1 stress-ng --cpu 2 --vm 1 --vm-bytes 256M --io 1 --timeout 180s >/dev/null 2>&1 &
  STRESS_PID=$!
fi

cleanup() {
  if [[ -n "$STRESS_PID" ]]; then
    kill "$STRESS_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "Running cyclictest at 1 kHz (interval=1000 us, prio=90, core=$CORE, loops=$CYCLES)..."
sudo cyclictest \
  -Sp90 \
  -a "$CORE" \
  -m \
  -n \
  -i 1000 \
  -l "$CYCLES" \
  -h 100 \
  -q \
  --histfile="$OUT_DIR/cyclictest_hist.txt"

echo "Running tactile_rt_cell C++20 1 kHz control loop ($CYCLES cycles)..."
sudo ./build/tactile_rt_cell \
  --cycles "$CYCLES" \
  --policy models/usbc_residual_mlp.bin \
  --csv "$OUT_DIR/cell_cycles.csv" \
  --hist "$OUT_DIR/cell_hist.csv"

python3 rt_profiling/plot_latency_histogram.py \
  --cyclictest-hist "$OUT_DIR/cyclictest_hist.txt" \
  --cell-csv "$OUT_DIR/cell_cycles.csv" \
  --out "$OUT_DIR/preempt_rt_jitter_histogram.png"

echo "Generated $OUT_DIR/preempt_rt_jitter_histogram.png"
