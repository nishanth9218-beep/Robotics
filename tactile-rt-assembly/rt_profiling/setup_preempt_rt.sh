#!/usr/bin/env bash
set -euo pipefail

# Linux PREEMPT_RT host preparation for deterministic < 30 us 1 kHz control loops.
# Recommended kernel boot args (/etc/default/grub -> GRUB_CMDLINE_LINUX_DEFAULT):
#   isolcpus=2,3 nohz_full=2,3 rcu_nocbs=2,3 irqaffinity=0,1 intel_idle.max_cstate=0 processor.max_cstate=1

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script targets a Linux PREEMPT_RT kernel (current OS: $(uname -s))."
  exit 1
fi

echo "[1/4] Checking kernel PREEMPT_RT status..."
uname -a
if [[ -f /sys/kernel/realtime ]]; then
  echo "/sys/kernel/realtime = $(cat /sys/kernel/realtime)"
else
  echo "WARNING: /sys/kernel/realtime not found. Verify you booted a PREEMPT_RT kernel."
fi

echo "[2/4] Setting CPU scaling governor to performance..."
if command -v cpupower >/dev/null 2>&1; then
  sudo cpupower frequency-set -g performance
else
  for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee "$gov" >/dev/null || true
  done
fi

echo "[3/4] Disabling RT throttling (kernel.sched_rt_runtime_us = -1)..."
sudo sysctl -w kernel.sched_rt_runtime_us=-1

echo "[4/4] Checking isolated cores and IRQ affinity..."
cat /sys/devices/system/cpu/isolated || true
echo "Done. Remember to pin tactile_rt_cell to an isolated core (default: core 2)."
