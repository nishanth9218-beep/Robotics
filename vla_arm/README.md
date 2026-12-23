# Vision-Language-Action (VLA) 6-DOF Robotic Arm Manipulation

End-to-end **PyTorch Vision-Language-Action (ACT-VLA)** pipeline in **MuJoCo** for language-conditioned pick, sort, and place of irregular 3D items under changing lighting and unseen object geometries.

## Architecture & Key Technologies

1. **MuJoCo Procedural 6-DOF Arm & Irregular Items (`scene_builder.py`)**
   - 6-DOF articulated arm (`joint_1_waist` through `joint_6_flange_yaw`) + parallel-jaw gripper with high-friction pads (`condim=4`).
   - Dual RGB-D sensors (`overhead_cam` + eye-in-hand `wrist_cam`).
   - 3 hollow sorting bins (`red`/left, `green`/center, `blue`/right) and irregular items split into **seen** shapes (`l_bracket`, `t_block`, `stepped_wedge`, `dumbbell`) and held-out **unseen** shapes (`cross_gear`, `jagged_rock`, `u_clip`).

2. **6-DOF Inverse Kinematics (`kinematics.py`)**
   - MuJoCo `mj_jacSite` Damped Least-Squares IK with nullspace posture regularization, joint-limit clamping, and mandatory FK verification (`pos_err <= 1.5 mm`).

3. **Depth Camera Point-Cloud Processing (`pointcloud.py`)**
   - Computes pinhole intrinsics from `cam_fovy` and OpenCV-aligned `T_world_cam` extrinsics (`R @ diag([1, -1, -1])`).
   - Unprojects dual-view metric depth + RGB into world coordinates, filters to workspace AABB, subsamples via Farthest Point Sampling (FPS), and encodes via a **PointNet++/EdgeConv 3D Point-Cloud Encoder** (`PointCloudEncoder`).

4. **Sim-to-Real Domain Randomization (`domain_randomization.py`)**
   - Randomizes key/fill/headlight intensity, color temperature, direction, shadows, table reflectance, camera extrinsics jitter, RGB brightness/contrast/gamma/noise, depth sensor noise/dropout, and object mass/friction.

5. **PyTorch ACT-VLA Model (`model.py`)**
   - Transformer language encoder + FiLM-conditioned CoordConv/SpatialSoftmax RGB encoders + 3D `PointCloudEncoder` + CVAE Action-Chunking Transformer Decoder predicting horizon-12 SE(3) (`pos + rot6d + gripper`) chunks with temporal ensembling.

## Quick Start

```bash
# 1. Collect 120 domain-randomized Oracle IK demonstrations
vla_arm/.venv/bin/python -m vla_arm.collect_demos --episodes 120

# 2. Train the PointCloudVLA model (uses Apple Silicon MPS / CUDA / CPU)
vla_arm/.venv/bin/python -m vla_arm.train_vla --epochs 30

# 3. Evaluate across nominal lighting, extreme lighting, and unseen irregular objects
vla_arm/.venv/bin/python -m vla_arm.evaluate_vla --episodes 10

# 4. Run unit tests
vla_arm/.venv/bin/python -m pytest vla_arm/tests -v
```
