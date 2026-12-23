# OmniVox: End-to-End 6-Camera 3D Semantic Occupancy & Closed-Loop MPC Engine

Real-time autonomous driving perception and planning stack transforming **6 synchronized surround-view RGB cameras** into a **3D semantic voxel occupancy grid**, **BEV velocity flow**, and **6-mode future trajectories** coupled to a **Kinematic Bicycle MPC** — targeting **30+ FPS (<33.3 ms)** on **NVIDIA Jetson AGX Orin** with local macOS (CPU/MPS) development parity.

## Architecture

```mermaid
flowchart LR
  Cams["6x Synchronized Cameras (256x704)"] --> BB["2D Depthwise-Separable FPN Backbone"]
  BB --> VP["Custom Fused CUDA Voxel Projection (zero intermediate 5D grids)"]
  VP --> OCC["Hybrid 3D-2D BEV Occupancy & Dynamic Flow Head"]
  OCC --> TRAJ["6-Mode Trajectory Head (3.0s Horizon)"]
  OCC --> ESDF["Time-Indexed ESDF + VRU Inflation"]
  TRAJ --> MPC["Kinematic Bicycle MPC (L-BFGS-B + AEB Guard)"]
  ESDF --> MPC
  MPC --> SIM["Closed-Loop Cut-In Verifier / CARLA 0.9.15+"]
```

## Key Differentiators

1. **Custom Differentiable Fused CUDA C++ Kernel (`csrc/voxel_proj_kernel.cu`) + TensorRT Plugin (`csrc/trt_plugin/`)**:
   - Computes 3D ego-to-camera projection in registers, caches camera extrinsics/intrinsics in `__shared__` memory, and performs multi-camera bilinear sampling directly into `(B, C, Z, Y, X)` without materializing 5D coordinate tensors.
   - Includes a full CUDA backward pass (`atomicAdd`) and an exact PyTorch reference fallback (`src/omnivox/ops/voxel_projection.py`) for macOS CPU/MPS development.
2. **Unstructured Indian Road Fine-Tuning (`configs/finetune_idd_unstructured.yaml`)**:
   - Stage 1 pretrains on structured **Occ3D-nuScenes** geometry (`configs/train_occ3d_nuscenes.yaml`).
   - Stage 2 adapts to **IDD / unstructured road edge cases** (`auto_rickshaw`, `livestock_animal`, `construction_barrier`, `two_wheeler`, `unmarked_road_edge`) using Focal + Lovasz-Softmax 3D mIoU optimization and class-balanced weighting.
3. **Closed-Loop Adversarial Cut-In Verification (`src/omnivox/sim/`)**:
   - Connects live 6-camera perception (no ground-truth state leakage) to `OccupancyESDF` + `KinematicBicycleMPC` across 4 adversarial cut-in scenarios (`highway_sudden_cutin`, `erratic_auto_rickshaw_weave`, `livestock_crossing_unmarked`, `construction_choke_blindside`) plus a production `CarlaClosedLoopBridge` (`src/omnivox/sim/carla_bridge.py`).

## Quickstart (Local Mac / Linux CPU / GPU)

```bash
# 1. Run unit tests (CUDA/reference parity, gradcheck, model/loss, MPC zero-collision)
.venv/bin/pytest -v

# 2. Train Stage 1 (Occ3D) + Stage 2 (IDD unstructured fine-tuning)
PYTHONPATH=src .venv/bin/python scripts/train_mvp.py --epochs 4 --max-batches 12

# 3. Run closed-loop adversarial cut-in verification (0 collisions target)
PYTHONPATH=src .venv/bin/python scripts/run_closed_loop_eval.py

# 4. Benchmark kernel parity + export verified ONNX & Orin trtexec script
PYTHONPATH=src .venv/bin/python scripts/benchmark_kernels.py
```

## Jetson AGX Orin / Linux CUDA Build

```bash
# Build PyTorch CUDA C++ extension (sm_80, sm_86, sm_87, sm_89)
.venv/bin/python setup.py build_ext --inplace

# Build TensorRT custom plugin (SM 87 for Jetson AGX Orin)
cmake -S csrc/trt_plugin -B csrc/trt_plugin/build -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build csrc/trt_plugin/build -j

# Convert ONNX -> TensorRT FP16 engine on Orin
./artifacts/build_orin_engine.sh
```
