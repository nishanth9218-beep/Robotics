# Tactical GPS-Denied P2P Drone Swarm Stack (PX4 + Gazebo + Zenoh/Raft + SE(3))

Decentralized **6–10 quadcopter swarm** exploring unmapped **3D indoor/urban environments** with **zero GPS** and **zero central server**—surviving mid-flight drone kills, ground station termination, and localized RF jamming.

## Architecture

```
+----------------------------------------------------------------------------------+
|                    Tactical Ground-Control Interface (Optional C2)               |
|  - Live HTTP C2 (tactical_gcs_server.py) & Interactive Replay HTML5 Canvas       |
|  - Kill Drones, Toggle RF Jammer, or Kill Ground Station (zero SPOF!)            |
+----------------------------------------+-----------------------------------------+
                                         | P2P Eclipse Zenoh (swarm/d<i>/...)
                                         v
+----------------------------------------------------------------------------------+
|                     Per-Drone Autonomous Companion Stack                         |
|  - P2P Raft + CRDT Gossip Consensus (zenoh_raft_gossip.py)                       |
|  - 3D Voxel Occupancy + ESDF + Frontier Clustering (voxel_3d.py)                 |
|  - Communication-Aware Corner Relay Planner (rf_propagation.py, relay_planner.py)|
|  - 7th-Order Minimum-Snap Trajectory Optimizer (min_snap.py)                     |
|  - SE(3) Geometric Tracking & Knife-Edge Narrow-Gap Controller (se3_controller.py)|
|  - 3D ORCA / Velocity Obstacles Collision Avoidance (orca_3d.py)                 |
+----------------------------------------+-----------------------------------------+
                                         | PX4 uXRCE-DDS / MAVSDK / MAVLink v2
                                         v
+----------------------------------------------------------------------------------+
|         PX4 SITL + Gazebo Harmonic (px4_gazebo/) or 6-DOF Sim (sim/)             |
|  - swarm_arena.sdf (concrete RF-attenuating walls + 0.56 m narrow windows)       |
|  - uxrce_mavsdk_bridge.py (/fmu/in/trajectory_setpoint, vehicle_visual_odometry) |
+----------------------------------------------------------------------------------+
```

## Quick Start

```bash
cd drone_swarm
make verify          # Validate SDF/XML & package structure
make test            # Run full unit & fault-tolerance suite
make demo-tactical   # 8-drone GPS-denied urban run (kill GCS + 3 drones + jammer)
make gcs             # Launch live interactive Tactical GCS at http://127.0.0.1:8765
make sitl-up         # Build & run PX4 + uXRCE-DDS + Gazebo Harmonic + Zenoh container
```
