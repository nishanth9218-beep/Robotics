# Real-Time Visual-Inertial Odometry (VIO) in Modern C++20

A custom, zero-ROS, tightly-coupled **Visual-Inertial Odometry (VIO)** pipeline written from scratch in **C++20** with **Eigen**, **OpenCV**, and **Ceres Solver**, architected for **60+ FPS** real-time execution on edge hardware.

## Key Engineering Highlights

1. **Lock-Free Multi-Threaded Pipeline (`SpscQueue` + Cache-Line Alignment)**
   - Wait-free bounded ring buffer (`vio::SpscQueue`) using `std::atomic` acquire/release semantics and 64-byte `alignas(64)` cache-line padding to eliminate false sharing between Producer, Frontend (KLT), and Backend (Ceres BA).
   - Fixed-capacity `FramePool` and pre-reserved scratch buffers to avoid heap churn on the hot path.

2. **On-Manifold IMU Preintegration (`ImuPreintegrator`)**
   - Midpoint integration on $SO(3) \times \mathbb{R}^3$ (Forster et al., TRO 2017) with analytical 15×15 error-state transition $F$, discrete noise propagation $G$, covariance $P_{ij}$, and bias Jacobians ($\frac{\partial \Delta R}{\partial b_g}, \frac{\partial \Delta v}{\partial b_{a,g}}, \frac{\partial \Delta p}{\partial b_{a,g}}$).
   - First-order bias corrections during optimization without re-integrating raw IMU samples unless bias drift exceeds threshold.

3. **High-Speed OpenCV KLT Frontend (`FeatureTracker`)**
   - Reuses cached optical flow image pyramids (`cv::buildOpticalFlowPyramid`) across consecutive frames.
   - Bidirectional forward-backward KLT consistency verification + epipolar RANSAC (`cv::findFundamentalMat`).
   - Spatial grid masking prioritizing long-lived feature tracks and parallax-driven keyframe selection.

4. **Tightly-Coupled Ceres Backend with Analytical Jacobians & Schur Marginalization**
   - Custom `PoseManifold` ($SE(3)$ right tangent perturbation), `ImuPreintegrationFactor`, and inverse-depth `VisualReprojectionFactor` with **analytical Jacobians** (avoiding AutoDiff `Jet` overhead).
   - Schur-complement marginalization (`MarginalizationInfo` / `MarginalizationFactor`) preserving past visual-inertial information when sliding the keyframe window.

## Build & Run

```bash
cd vio_cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Run Synthetic 6-DoF Benchmark (60+ FPS & ATE/RPE evaluation)

```bash
./build/vio_runner --duration 6.0 --fps 60
```

### Run on EuRoC MAV Dataset

```bash
./build/vio_runner --euroc /path/to/MH_01_easy/mav0
```
