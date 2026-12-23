# Real-Time Tactile & Force-Controlled Robotic Assembly (`tactile-rt-assembly`)

A deterministic **1 kHz C++20** assembly control stack and **MuJoCo 0.02 mm blind insertion** benchmark combining a passivity-bounded **SE(3) Cartesian Impedance Controller** with a zero-allocation **Residual RL MLP policy** trained from pure 6-axis force-torque and 16-taxel tactile feedback.

---

## Architecture

```
1 kHz Real-Time Thread (SCHED_FIFO / mlockall / isolcpus on PREEMPT_RT Linux)
  ├── 6-Axis F/T + 16-Taxel Tactile EMA Filter (allocation-free)
  ├── 34D Blind Observation Builder (rel pose, twist, filtered F/T, 16 taxels)
  ├── ResidualMlpPolicy (34 -> 64 -> 64 -> 6 Tanh, TRT1 binary, ~1.1 us/call)
  ├── Classical Impedance + Spiral Equilibrium Reference (force-bounded Z lead)
  └── CartesianImpedanceController (SE(3) log-map, critical damping, energy tank, F/tau clamps)
         │
         ▼ (wait-free SPSC ring buffer)
Non-RT Thread (ROS 2 `assembly_cell_node` telemetry / logging / diagnostics)
```

### Key Components
- **C++20 Real-Time Core** (`cpp/include/tactile_rt/`, `cpp/src/`):
  - `CartesianImpedanceController`: Critically damped SE(3) stiffness/damping law with shortest-arc quaternion log-map orientation error, passivity energy-tank scaling on residual energy injection, and hard force/torque/slew-rate safety clamps (`types.hpp`, `impedance_controller.cpp`).
  - `ResidualMlpPolicy`: Pre-allocated fixed-size Eigen MLP (`34 -> 64 -> 64 -> 6`, `tanh` activations) with offline `TRT1` binary and JSON weight loading and zero heap allocations during `Infer()` (`residual_policy.cpp`).
  - `RtLoopRunner` & `LatencyProfiler`: Uses `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)`, `mlockall(MCL_CURRENT | MCL_FUTURE)`, `SCHED_FIFO`, and `pthread_setaffinity_np` on Linux `PREEMPT_RT` (with `mach_wait_until` fallback on macOS for functional testing), recording wakeup jitter and compute latency into pre-allocated 1 µs histogram buckets (`rt_loop.cpp`).
  - `SpscRingBuffer`: Cache-line-aligned wait-free ring buffer decoupling the 1 kHz control thread from ROS 2 / telemetry (`spsc_ring_buffer.hpp`).
  - `tactile_rt_c` (`c_api.h` / `c_api.cpp`): Shared C ABI loaded by Python/MuJoCo so RL training and evaluation run through the exact C++20 controller.
- **MuJoCo 0.02 mm Blind USB-C Environment & Residual PPO** (`python/tactile_rt/`):
  - `mjcf_usbc.py`: Contact-rich USB-C plug (`8.34 mm × 2.56 mm × 6.65 mm`, `0.25 mm` chamfered tip) and receptacle with **0.02 mm radial clearance** (`0.25 ms` physics substep, Newton solver, `noslip_iterations=12`).
  - `UsbcInsertionEnv`: Pure blind 34D observation (`rel_pose` 6D, `twist` 6D, 6-axis F/T, 16-taxel tactile normal pressure distribution), randomized initial blind receptacle misalignment (`±0.55 mm` XY, `±0.52°` roll/pitch/yaw), 50 Hz residual outer loop over the 1 kHz C++ impedance inner loop.
  - `train_residual_ppo.py` & `eval_benchmark.py`: Multi-process PPO trainer exporting weights directly to `models/usbc_residual_mlp.bin` (`TRT1` format) and evaluating closed-loop C++ deployment.
- **ROS 2 Deployment Package** (`ros2_ws/src/tactile_assembly_ros2/`):
  - `assembly_cell_node`: Decouples the 1 kHz `RtLoopRunner` thread from 50 Hz ROS 2 telemetry publishing (`/assembly/rt_telemetry`).
- **`PREEMPT_RT` & `cyclictest` Profiling Suite** (`rt_profiling/`):
  - `setup_preempt_rt.sh`, `run_cyclictest_and_cell.sh`, and `plot_latency_histogram.py`.

---

## Verified Results (Observed on macOS arm64 Development Host)

### 1. C++20 Closed-Loop 0.02 mm Blind USB-C Insertion (MuJoCo)
Both policies execute through the exact `libtactile_rt_c` C++20 `InsertionPipeline` at **1 kHz** (`configs/usbc_002mm.yaml`), evaluated over `1.5 s` max horizon with blind receptacle offsets (`±0.55 mm` XY, `±0.52°` tilt/yaw):

| Controller (1 kHz C++20) | Split | Success Rate | Mean Insert Time | P95 Insert Time | Mean Depth | Max Peak Force |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical Impedance + Spiral (Baseline)** | 50 ep | 44.0% | 0.846 s | 1.236 s | 2.71 mm | 5.24 N |
| **Residual RL (`TRT1`) + C++ Impedance** | 50 ep | **62.0%** | **0.767 s** | **1.090 s** | **3.69 mm** | 5.53 N |
| **Classical Impedance + Spiral (Baseline)** | 30 ep | 46.7% | 0.860 s | 1.254 s | 2.90 mm | 5.20 N |
| **Residual RL (`TRT1`) + C++ Impedance** | 30 ep | **76.7%** | **0.772 s** | **1.106 s** | **4.45 mm** | 5.40 N |

### 2. C++20 Compute & Timing Measurements
- **Residual MLP inference (`ResidualMlpPolicy::Infer`, 10,000 calls)**: `1.07 µs` average (`tactile_rt_tests`).
- **Full 1 kHz control cycle compute (`tactile_rt_cell --cycles 5000 --policy models/usbc_residual_mlp.bin`)**: `p99 = 9.00 µs`, `max = 43.42 µs` (< 5% of the `1000 µs` period budget).
- **Non-RT macOS wakeup jitter reference (`mach_wait_until`)**: `p50 = 205.71 µs`, `p99 = 250.54 µs`, `max = 6084.04 µs` (recorded in `rt_profiling/results/macos_latency_profile.png`), confirming why a Linux `PREEMPT_RT` kernel with isolated cores is required for `< 30 µs` worst-case wakeup jitter.

---

## Build, Train & Benchmark

### C++20 Core & Tests
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/tactile_rt_cell --cycles 5000 --policy models/usbc_residual_mlp.bin
```

### Python / MuJoCo Residual RL & Benchmark (`uv`)
```bash
PYTHONPATH=python uv run --extra dev pytest -v
PYTHONPATH=python uv run python -m tactile_rt.rl.train_residual_ppo --updates 50 --envs 8 --out-dir models
PYTHONPATH=python uv run python -m tactile_rt.rl.eval_benchmark --episodes 50 --weights models/usbc_residual_mlp.bin --out-json models/benchmark_results.json
```

### Linux `PREEMPT_RT` & `cyclictest` Profiling (`< 30 µs` Target)
Boot a `PREEMPT_RT` Linux kernel with isolated cores (e.g. `isolcpus=2,3 nohz_full=2,3 rcu_nocbs=2,3 irqaffinity=0,1`) and run:
```bash
./rt_profiling/setup_preempt_rt.sh
sudo ./rt_profiling/run_cyclictest_and_cell.sh 100000 2
```
This runs `cyclictest -Sp90 -a 2 -m -n -i 1000 -l 100000 -h 100` alongside `tactile_rt_cell` under `stress-ng` background load and generates `rt_profiling/results/preempt_rt_jitter_histogram.png` with the `30 µs` budget marker.

### ROS 2 Node Build
```bash
cd ros2_ws
colcon build --packages-select tactile_assembly_ros2
source install/setup.bash
ros2 launch tactile_assembly_ros2 assembly_cell.launch.py residual_weights_path:=$(pwd)/../models/usbc_residual_mlp.bin
```
