# Sim-to-Real 500 Hz Neural Locomotion Controller (12-DOF Quadruped)

Production-grade **Sim-to-Real Reinforcement Learning** locomotion stack targeting **500 Hz edge deployment** in compiled **C++20 / Eigen3**, trained and verified end-to-end in **MuJoCo** across stairs, slippery oil (`μ = 0.08`), uneven rubble, sloped ramps, dynamic **5 kg payload drops**, and **heavy lateral external kicks**.

---

## Core Architecture & Top 0.1% Differentiators

### 1. Rapid Motor Adaptation (RMA) Online Latent Encoder (`RMAEncoder`)
- **50 ms Temporal Ring Buffer**: Captures the last **25 ticks at 500 Hz** (`57`-D proprioception per tick: body angular velocity, projected gravity, IMU accelerometer, joint position error, joint velocity, motor torque, and previous action).
- **1D Temporal CNN (`57 -> 64 -> 64 -> 64 -> 8-D latent`)**: Runs online in C++ (`cpp/src/rma_encoder.cpp`) to infer an `8-D` latent environment vector $\hat{z}_t$ plus auxiliary interpretable estimates of **ground friction $\hat{\mu}$**, **local slope $(\hat{\theta}_x, \hat{\theta}_y)$**, and **payload mass $\hat{m}_{\text{payload}}$**.
- Trained via **2-stage Asymmetric PPO + DAgger**: Phase 1 Teacher observes privileged simulator state (`friction, slope, payload, motor strength, foot contacts`); Phase 2 Student distills $\hat{z}_t$ from the 50 ms proprioceptive window under live student rollouts.

### 2. Blind Proprioceptive Terrain Estimation (`BlindTerrainEstimator`)
- **Zero Vision / Depth Sensors**: Estimates a **99-cell (`11 × 9`)** robot-centric local terrain height map purely from joint torques, joint kinematics, and IMU data.
- **Analytical Leg FK & Jacobian Wrench Estimator (`compute_kinematics_and_forces`)**: Computes exact 3-DOF leg forward kinematics and damped least-squares ground reaction forces $\hat{f}_{\text{GRF}} = -(J J^T + \lambda I)^{-1} J \tau$, continuous foot contact probabilities, and tangential-to-normal slip ratios.
- Feeds a temporal 1D-CNN + kinematics MLP (`216 -> 128 -> 64 -> 99`) and compresses the estimated height map into a `16-D` terrain latent consumed by the actor policy.

### 3. Hardware-in-the-Loop (HIL) Actuator Thermal & Torque Protection (`HilThermalGuard`)
- **2-Node Lumped-Parameter RC Thermal Model** (copper winding $T_w$ + stator housing $T_h$) per actuator running every 2 ms tick:
  - Temperature-dependent copper resistance $R_w(T_w) = R_0 (1 + \alpha_{\text{Cu}}(T_w - 25^\circ\text{C}))$
  - Copper Joule loss $I^2 R_w(T_w)$ + speed-dependent core/friction losses
- **Smooth Cosine Thermal Derating**: Smoothly scales maximum torque from `1.0` down to `0.25` between `T_soft = 95°C` and `T_hard = 120°C`, with latched hysteresis fault protection (`hard_limit_c` resets only once cooled below `soft_limit_c`) to prevent thermal chattering.
- **Back-EMF Torque-Speed Envelope & Slew-Rate Limiter**: Bounds $|\dot{\tau}| \le 650\text{ Nm/s}$ (`1.3 Nm` per 2 ms tick) to protect gearboxes and motor drivers.

---

## Repository Layout

- `assets/`
  - `quadruped_12dof.xml`: 12-DOF quadruped MJCF with dynamic payload body, foot touch sensors, and IMU sensors.
  - `generate_gauntlet_world.py`: Generates `world_flat.xml` and `world_gauntlet.xml` (oil slick, ascending/descending stairs, 42-piece rubble field, and ramps).
- `cpp/`
  - `include/locomotion/` & `src/`: Zero-allocation 500 Hz C++20 controller (`LocomotionController`, `RMAEncoder`, `BlindTerrainEstimator`, `HilThermalGuard`, `nn_layers`, and `c_api` shared library `liblocomotion_500hz.dylib`).
  - `src/main_benchmark.cpp`: 10,000-tick (20s @ 500 Hz) latency & headroom benchmark.
  - `tests/test_controller.cpp`: C++ unit tests for FK/Jacobian GRF, HIL thermal hysteresis & slew-rate limiting, and 500 Hz inference.
- `python/rl/`
  - `constants.py`, `models.py`: Shared constants and PyTorch architectures matching C++ 1-to-1.
  - `env.py`, `vec_env.py`: Domain-randomized MuJoCo environment (friction, slope, 5 kg payload drop, kicks, stairs/oil/rubble).
  - `train_phase1_ppo.py`: Asymmetric Teacher PPO trainer.
  - `train_phase2_rma_terrain.py`: Online DAgger distillation for RMA 50 ms encoder & Blind Terrain Estimator + `.rma1` weight export & C++ numerical parity check.
  - `eval_gauntlet.py`: Closed-loop MuJoCo gauntlet runner calling the compiled C++ `liblocomotion_500hz.dylib` at 500 Hz.
- `python/tests/test_pipeline.py`: Integration tests for weight export, PyTorch-to-C++ parity, and closed-loop stepping.

---

## Build, Train, & Verify

```bash
# 1. Build C++ 500 Hz controller, shared library, tests, and benchmark
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j8
ctest --test-dir cpp/build --output-on-failure
./cpp/build/benchmark_500hz

# 2. Generate MuJoCo worlds & set up Python environment
uv sync --python 3.12
.venv/bin/python assets/generate_gauntlet_world.py

# 3. Phase 1 Teacher PPO + Phase 2 RMA & Blind Terrain Distillation
.venv/bin/python -m python.rl.train_phase1_ppo --num-envs 8 --num-iters 140 --steps-per-env 192
.venv/bin/python -m python.rl.train_phase2_rma_terrain --num-iters 60

# 4. Closed-loop 500 Hz C++ Gauntlet Evaluation in MuJoCo
.venv/bin/python -m python.rl.eval_gauntlet
```
