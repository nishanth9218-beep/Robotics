# Autonomous Mobile Robot (AMR) Fleet Stack — ROS 2 Jazzy

A complete **multi-architecture (`amd64` + `arm64`)** containerized warehouse fleet platform built for **ROS 2 Jazzy Jalisco** and **Gazebo Harmonic**, managing **5+ virtual AMRs (`amr_01..amr_05`) alongside 1 physical NVIDIA Jetson Orin Nano rover (`amr_jetson`)** over **Eclipse Zenoh (`rmw_zenoh_cpp`)**, complete with a **browser-based WMS order dashboard**, **CBS multi-agent path finding**, a **custom C++ `ros2_control` hardware interface**, a **custom C++ Nav2 `SemanticLayer` costmap plugin**, and **AprilTag `< 5 mm` precision auto-docking**.

## Architecture

```
+-----------------------------------------------------------------------------+
|                        Warehouse Fleet Layer (amr_fleet)                    |
|  - Priority Task Scheduler (nearest-AMR assignment, pickup -> dropoff)     |
|  - Mutual-Exclusion Conflict Zones & Proximity Yielding (/fleet/status)    |
+--------------------------------------+--------------------------------------+
                                       | NavigateToPose (/amr_01, /amr_02, ...)
                                       v
+-----------------------------------------------------------------------------+
|                    Nav2 Stack (amr_navigation, per AMR)                     |
|  - SmacPlanner2D Global Planner  |  MPPIController (30/20 Hz dyn avoidance) |
|  - ObstacleLayer (0s persistence)|  VelocitySmoother + CollisionMonitor     |
+--------------------------------------+--------------------------------------+
                                       | cmd_vel -> Gazebo / micro-ROS MCU
                                       v
+-----------------------------------------------------------------------------+
|             State Estimation & SLAM (amr_localization, per AMR)             |
|  - 2D ICP LiDAR Odometry (/<ns>/lidar/odom with adaptive RMSE covariance)   |
|  - robot_localization EKF: wheel/odom + lidar/odom + imu/data -> odom->base |
|  - SLAM Toolbox (online async mapping) & AMCL (saved-map localization)      |
+--------------------------------------+--------------------------------------+
          ^ Simulation (amr_gazebo)                     ^ Physical Rover
+---------+------------------------+          +---------+--------------------+
| Gazebo Harmonic (warehouse.sdf)  |          | Jetson Orin Nano + micro-ROS |
| - 20x16m warehouse & pallet racks|          | - RPLIDAR S2/A2 (/scan)      |
| - Moving carts (dynamic_cart_1/2)|          | - ESP32/STM32 PI + encoders  |
+----------------------------------+          +------------------------------+
```

## Repository Layout

- `src/amr_description/`: Differential-drive rover URDF/Xacro (`0.52m x 0.40m`, 2D 360° LiDAR, 9-DOF IMU, Gazebo Harmonic plugins toggleable via `use_gazebo:=true|false`).
- `src/amr_gazebo/`: `warehouse.sdf` with racks, static pallets, and 2 moving obstacle carts (`dynamic_obstacles_node.py`), plus single-AMR (`sim_single.launch.py`) and 2-AMR fleet (`sim_fleet.launch.py`) launchers.
- `src/amr_localization/`: `ekf.yaml` fusing 3 inputs (`wheel/odom`, `lidar/odom`, `imu/data`), pure-Python 2D ICP `lidar_odometry_node`, `ekf_monitor_node` (NIS outlier diagnostics), `slam_toolbox`, and `amcl`.
- `src/amr_navigation/`: Nav2 Jazzy MPPI controller, `SmacPlanner2D`, rapid-clearing `ObstacleLayer`, `CollisionMonitor` stop/slowdown polygons, and generated `warehouse_map.pgm`.
- `src/amr_fleet/`: **Conflict-Based Search (CBS)** MAPF solver ([cbs_solver.py](src/amr_fleet/amr_fleet/cbs_solver.py)), **AprilTag `< 5 mm` visual servoing docking** ([apriltag_docking_core.py](src/amr_fleet/amr_fleet/apriltag_docking_core.py)), battery-aware order handoff (`< 20%`), and `fleet_manager_node`.
- `src/amr_wms/`: Browser-based **WMS Order Dashboard** ([wms_server.py](src/amr_wms/amr_wms/wms_server.py)) running live over Zenoh or standalone (`make wms` on `http://127.0.0.1:8080`).
- `src/amr_hardware_cpp/`: Custom **C++ `ros2_control` `SystemInterface`** plugin (`amr_hardware_cpp/DiffDriveSystemHardware`) supporting USB-UART MCU and loopback mode.
- `src/amr_semantic_costmap/`: Custom **C++ Nav2 `Costmap2D` `SemanticLayer`** plugin (`amr_semantic_costmap::SemanticLayer`) classifying `human` (short-TTL slowdown ring) vs `dropped_pallet` (persistent lethal reroute).
- `src/amr_hardware/`: Unified `bringup_hardware.launch.py` (`ros2_control_cpp | ros2_control_mock | generic_serial | microros`), RPLIDAR & Madgwick IMU configs, and thermal/sensor health watchdog.
- `firmware/microros_rover/`: PlatformIO C++ micro-ROS firmware for **ESP32-S3** and **STM32 Nucleo-F446RE** with 50 Hz closed-loop PI wheel velocity control, 300 ms `cmd_vel` watchdog, and hardware E-stop.
- `deploy/jetson_orin_nano/`: udev rules (`/dev/rplidar`, `/dev/microros_mcu`), `systemd` unit, and `deploy_jetson.sh`.
- `docker/`: Multi-arch `Dockerfile.sim` (with browser noVNC GUI for macOS/Linux) and ARM64 `Dockerfile.jetson`.

## Quick Start

### 1. Run Local Verification, Benchmarks & Browser WMS Dashboard (macOS / Linux)
```bash
make test
make verify
make benchmark
make wms   # Opens browser WMS Order Dashboard at http://127.0.0.1:8080
```

### 2. Run Multi-AMR Simulation with Browser GUI (macOS Apple Silicon / Linux)
```bash
make novnc
# Open http://localhost:6080 in your browser to view Gazebo Harmonic + RViz2
```
Once running, dispatch concurrent cross-warehouse missions:
```bash
docker compose -f docker/docker-compose.yml exec sim-novnc \
  bash -lc "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && ros2 run amr_fleet dispatch_cli --demo"
```

### 3. Single-AMR SLAM Mapping Mode
```bash
make sim-slam
```

### 4. Flash MCU & Deploy to Jetson Orin Nano
```bash
# Flash ESP32-S3 or STM32 micro-ROS controller
cd firmware/microros_rover && pio run -e esp32s3_rover -t upload

# Deploy ROS 2 Jazzy ARM64 stack + udev rules + systemd service to Jetson
./deploy/jetson_orin_nano/deploy_jetson.sh jetson@192.168.1.50 amr_01
```

---

## Performance Benchmarks

### Deterministic Algorithm Benchmarks (Measured on Host Python 3.15, Apple Silicon ARM64)
Reproduce locally via `make benchmark` ([scripts/benchmark_stack.py](scripts/benchmark_stack.py)):

| Module | Workload | Latency (Mean / p95) | Throughput / Accuracy |
| :--- | :--- | :---: | :--- |
| **3-Sensor Planar EKF** (`ekf_core.py`) | 20 m path + 3 s slick-floor wheel-slip burst | `0.20 ms` / `0.24 ms` | **`0.83%` drift** vs `109.02%` wheel-only (`78` slip outliers gated via NIS) |
| **$O(N)$ Spatial-Hash Trimmed 2D ICP** (`lidar_odometry_core.py`) | 159 pts/scan + 10% corrupted moving-cart rays | `12.90 ms` / `13.25 ms` | **`77.5 Hz` max rate**, `0.0033 m` residual RMSE |
| **Fleet Coordinator + `TimeSpaceReserver`** (`fleet_core.py`) | 10 AMRs, 200 queued tasks, 15-step reservation | `0.21 ms` | Conflict-free batch dispatch |
| **5-Robot CBS Narrow-Intersection MAPF** (`cbs_solver.py`) | 5 robots crossing `1.2 m` intersection simultaneously | **`3.01 ms`** | **Zero vertex/edge-swap conflicts** |

### Live Hardware / Gazebo Runtime Profiling
Run [scripts/profile_ros2_runtime.py](scripts/profile_ros2_runtime.py) during live Gazebo simulation or on your physical Jetson/Raspberry Pi rover to record real sensor Hz, end-to-end period jitter, and SoC temperature:
```bash
python3 scripts/profile_ros2_runtime.py --robot amr_01 --duration 15
```

| Metric | Target | Measured (`profile_ros2_runtime.py`) |
| :--- | :---: | :--- |
| `/amr_01/scan` Rate | `10–15 Hz` | *Run on target hardware / Gazebo* |
| `/amr_01/odometry/filtered` (EKF) | `50 Hz` | *Run on target hardware / Gazebo* |
| `/amr_01/cmd_vel` Control Loop | `20 Hz` | *Run on target hardware / Gazebo* |
| Physical Corridor Localization Drift (10 m) | `< 2%` | *Measure start-to-return error on floor tape* |

---

## Budget Physical Rover BOM (~₹15,000–₹20,000 Build)

You do not need an expensive industrial chassis to prove real-world sensor noise & hardware latency handling. This stack's `ros2_control` + `generic_serial` / `microros` adapters map directly onto an accessible ~₹15k–₹20k build:

| Component | Budget Option (~₹) | Driver Adapter in This Repo |
| :--- | :--- | :--- |
| **Compute SBC** | Raspberry Pi 4/5 (4 GB) or used Jetson Nano (~₹5,500–₹8,500) | `amr_hardware` (`lean:=true` Nav2 profile) |
| **2D LiDAR** | RPLIDAR A1M8 / LDROBOT LD19 (~₹4,500–₹6,500) | `rplidar_ros` (`config/rplidar_s2.yaml`) |
| **Microcontroller + IMU** | ESP32-S3 + BNO085 / MPU6050 (~₹1,200) | `firmware/microros_rover` or `generic_serial_bridge_node` |
| **Motors, Encoders & Driver** | 2× JGA25-370 encoder gearmotors + TB6612FNG / BTS7960 (~₹2,200) | `firmware/microros_rover/src/main.cpp` |
| **Power & Chassis** | 3S LiPo + 5V UBEC + laser-cut / 3D-printed frame (~₹2,000) | `amr_description/urdf/amr_rover.urdf.xacro` |

