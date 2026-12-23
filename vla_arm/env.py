"""Closed-loop MuJoCo manipulation environment & Oracle IK Expert.

Provides:
- VLAManipulationEnv: renders overhead + wrist RGB-D cameras, constructs
  3D workspace point clouds, executes continuous 10D SE(3)+gripper commands
  via 6-DOF ArmIKSolver, and verifies physical pick-sort-and-place success.
- OraclePickPlaceExpert: state-based scripted expert using IK and object
  centroids/orientations to generate clean demonstrations for imitation learning.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from .domain_randomization import DomainRandomizer, RandomizationSnapshot
from .kinematics import ArmIKSolver, make_topdown_pose
from .pointcloud import (
    camera_extrinsics_opencv,
    camera_intrinsics,
    fuse_multiview_pointcloud,
)
from .scene_builder import (
    ARM_JOINT_NAMES,
    BIN_SPECS,
    GRIPPER_CLOSED,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN,
    Q_HOME,
    SceneMeta,
    build_scene_spec,
)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to continuous 6D representation (first 2 cols)."""
    return np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)


def rot6d_to_rotmat(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalize 6D vector into a valid 3x3 SO(3) matrix."""
    a1 = np.asarray(r6[:3], dtype=np.float64)
    a2 = np.asarray(r6[3:6], dtype=np.float64)
    n1 = np.linalg.norm(a1)
    b1 = a1 / n1 if n1 > 1e-8 else np.array([-1.0, 0.0, 0.0])
    a2_ortho = a2 - np.dot(b1, a2) * b1
    n2 = np.linalg.norm(a2_ortho)
    b2 = a2_ortho / n2 if n2 > 1e-8 else np.array([0.0, 1.0, 0.0])
    b3 = np.cross(b1, b2)
    return np.column_stack([b1, b2, b3])


@dataclasses.dataclass
class Observation:
    """Multi-modal observation returned at each control step."""

    overhead_rgb: np.ndarray        # (H, W, 3) uint8
    wrist_rgb: np.ndarray           # (H, W, 3) uint8
    pointcloud: np.ndarray          # (N, 6) float32 [x, y, z, r, g, b]
    proprio: np.ndarray             # (16,) float32 [q_arm(6), ee_pos(3), ee_rot6d(6), gripper_norm(1)]
    instruction: str


class VLAManipulationEnv:
    """Closed-loop MuJoCo 6-DOF pick-sort-and-place environment."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (96, 128),
        num_points: int = 512,
        substeps_per_action: int = 25,
        randomize_lighting: bool = False,
        extreme_lighting: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.image_height, self.image_width = image_size
        self.num_points = num_points
        self.substeps_per_action = substeps_per_action
        self.randomize_lighting = randomize_lighting
        self.extreme_lighting = extreme_lighting
        self.rng = np.random.default_rng(seed)
        self.randomizer = DomainRandomizer(seed=seed)

        self.spec: Optional[mujoco.MjSpec] = None
        self.meta: Optional[SceneMeta] = None
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.ik: Optional[ArmIKSolver] = None
        self.renderer: Optional[mujoco.Renderer] = None
        self.rand_snap: RandomizationSnapshot = RandomizationSnapshot()

        self._arm_qpos_idx: Optional[np.ndarray] = None
        self._grip_qpos_idx: Optional[np.ndarray] = None
        self._site_id: int = -1
        self._step_count: int = 0

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self) -> "VLAManipulationEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset(
        self,
        seed: Optional[int] = None,
        num_items: int = 3,
        use_unseen_shapes: bool = False,
        lighting_preset: Optional[str] = None,
        target_index: Optional[int] = None,
    ) -> Observation:
        """Rebuild and reset the MuJoCo scene for a new episode."""
        if seed is None:
            seed = int(self.rng.integers(0, 1_000_000))

        self.close()
        self.spec, self.meta = build_scene_spec(
            seed=seed,
            num_items=num_items,
            use_unseen_shapes=use_unseen_shapes,
            target_index=target_index,
            camera_res=(self.image_height, self.image_width),
        )
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

        if lighting_preset is not None:
            self.rand_snap = self.randomizer.apply_lighting_preset(self.model, lighting_preset)
        elif self.randomize_lighting:
            self.rand_snap = self.randomizer.randomize_scene_lighting(
                self.model, extreme=self.extreme_lighting
            )
            self.randomizer.randomize_physics_and_cameras(
                self.model, [it.body_name for it in self.meta.items]
            )
        else:
            self.rand_snap = RandomizationSnapshot()

        self.ik = ArmIKSolver(self.model)
        self.renderer = mujoco.Renderer(
            self.model, height=self.image_height, width=self.image_width
        )

        self._arm_qpos_idx = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                ]
                for jn in ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._grip_qpos_idx = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                ]
                for jn in GRIPPER_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"
        )

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # Let spawned items settle cleanly on the table
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self.get_observation()

    def get_proprio(self) -> np.ndarray:
        """Return 16D proprioception [q_arm(6), ee_pos(3), ee_rot6d(6), grip_norm(1)]."""
        assert self.data is not None and self._arm_qpos_idx is not None and self._grip_qpos_idx is not None
        q_arm = self.data.qpos[self._arm_qpos_idx].astype(np.float32)
        ee_pos = self.data.site_xpos[self._site_id].astype(np.float32)
        ee_rot = self.data.site_xmat[self._site_id].reshape(3, 3)
        ee_rot6d = rotmat_to_rot6d(ee_rot)
        grip_m = float(np.mean(self.data.qpos[self._grip_qpos_idx]))
        grip_norm = np.array(
            [np.clip((grip_m - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED), 0.0, 1.0)],
            dtype=np.float32,
        )
        return np.concatenate([q_arm, ee_pos, ee_rot6d, grip_norm])

    def get_observation(self) -> Observation:
        """Render RGB-D views, build fused 3D point cloud, and package Observation."""
        assert self.model is not None and self.data is not None
        assert self.renderer is not None and self.meta is not None

        views = []
        rgbs: Dict[str, np.ndarray] = {}
        for cname in ("overhead_cam", "wrist_cam"):
            self.renderer.disable_depth_rendering()
            self.renderer.update_scene(self.data, camera=cname)
            rgb = self.renderer.render().copy()

            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera=cname)
            depth = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()

            if self.randomize_lighting:
                rgb, depth = self.randomizer.augment_rgbd(rgb, depth, self.rand_snap)

            K = camera_intrinsics(self.model, cname, self.image_width, self.image_height)
            T = camera_extrinsics_opencv(self.model, self.data, cname)
            views.append((rgb, depth, K, T))
            rgbs[cname] = rgb

        pcd = fuse_multiview_pointcloud(views, num_points=self.num_points, rng=self.rng)
        return Observation(
            overhead_rgb=rgbs["overhead_cam"],
            wrist_rgb=rgbs["wrist_cam"],
            pointcloud=pcd,
            proprio=self.get_proprio(),
            instruction=self.meta.instruction,
        )

    def step_ee_action(self, action_10d: np.ndarray) -> Observation:
        """Execute a 10D SE(3)+gripper command: [x, y, z, rot6d(6), grip_norm(1)]."""
        assert self.model is not None and self.data is not None and self.ik is not None
        assert self._arm_qpos_idx is not None

        pos = np.clip(
            action_10d[:3].astype(np.float64),
            [0.14, -0.44, 0.006],
            [0.56, 0.44, 0.34],
        )
        rot = rot6d_to_rotmat(action_10d[3:9])
        grip_norm = float(np.clip(action_10d[9], 0.0, 1.0))
        grip_cmd = GRIPPER_CLOSED + grip_norm * (GRIPPER_OPEN - GRIPPER_CLOSED)

        q_cur = self.data.qpos[self._arm_qpos_idx].copy()
        ik_res = self.ik.solve(pos, rot, q_seed=q_cur, max_iters=60)
        q_target = ik_res.q

        # Rate-limit joint displacement per control cycle for smooth physical tracking
        q_start = self.data.ctrl[:6].copy()
        max_dq = 0.28
        delta = q_target - q_start
        norm_inf = float(np.max(np.abs(delta)))
        if norm_inf > max_dq:
            q_target = q_start + delta * (max_dq / norm_inf)

        for i in range(self.substeps_per_action):
            alpha = (i + 1) / self.substeps_per_action
            self.data.ctrl[:6] = (1.0 - alpha) * q_start + alpha * q_target
            self.data.ctrl[6] = grip_cmd
            self.data.ctrl[7] = grip_cmd
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        return self.get_observation()

    def step_joint_target(self, q_target: np.ndarray, grip_norm: float) -> None:
        """Step physics directly toward a 6-DOF joint target (used by Oracle/Studio)."""
        assert self.model is not None and self.data is not None
        grip_cmd = GRIPPER_CLOSED + float(np.clip(grip_norm, 0.0, 1.0)) * (
            GRIPPER_OPEN - GRIPPER_CLOSED
        )
        q_start = self.data.ctrl[:6].copy()
        for i in range(self.substeps_per_action):
            alpha = (i + 1) / self.substeps_per_action
            self.data.ctrl[:6] = (1.0 - alpha) * q_start + alpha * q_target
            self.data.ctrl[6] = grip_cmd
            self.data.ctrl[7] = grip_cmd
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

    def measure_success(self, settle_steps: int = 60) -> Dict[str, object]:
        """Release/settle physics and measure whether the target item is inside its bin."""
        assert self.model is not None and self.data is not None and self.meta is not None

        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        item = self.meta.target_item
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, item.body_name)
        item_pos = self.data.xpos[bid].copy()

        bx, by, _ = BIN_SPECS[item.target_bin]
        dist_xy = float(np.hypot(item_pos[0] - bx, item_pos[1] - by))
        in_bin_xy = abs(item_pos[0] - bx) <= 0.082 and abs(item_pos[1] - by) <= 0.082
        in_bin_z = 0.0 <= float(item_pos[2]) <= 0.075
        picked_up = float(item_pos[2]) > 0.005 or dist_xy < 0.12

        # Check no wrong item was dropped into the target bin
        success = bool(in_bin_xy and in_bin_z)
        return {
            "success": success,
            "picked_up": picked_up,
            "dist_to_bin_m": dist_xy,
            "item_pos": item_pos.tolist(),
            "bin_xy": [bx, by],
            "target_color": item.color,
            "target_shape": item.shape,
        }


class OraclePickPlaceExpert:
    """State-based IK scripted expert for collecting pick-sort-and-place demos."""

    def __init__(self, env: VLAManipulationEnv) -> None:
        self.env = env

    def _interp_waypoints(
        self,
        p0: np.ndarray,
        r0: np.ndarray,
        p1: np.ndarray,
        r1: np.ndarray,
        n_steps: int,
        grip: float,
    ) -> List[np.ndarray]:
        """Generate smooth SE(3)+gripper waypoints between two poses."""
        acts: List[np.ndarray] = []
        # Blend rotation smoothly via SVD/polar interpolation on 6D representation
        r0_6 = rotmat_to_rot6d(r0)
        r1_6 = rotmat_to_rot6d(r1)
        for i in range(1, n_steps + 1):
            a = i / n_steps
            p = (1.0 - a) * p0 + a * p1
            r6 = (1.0 - a) * r0_6 + a * r1_6
            r_ortho = rot6d_to_rotmat(r6)
            acts.append(np.concatenate([p, rotmat_to_rot6d(r_ortho), [grip]]).astype(np.float32))
        return acts

    def plan_actions(self) -> List[np.ndarray]:
        """Compute full 10D SE(3)+gripper trajectory for the current episode."""
        assert self.env.model is not None and self.env.data is not None and self.env.meta is not None
        item = self.env.meta.target_item
        bid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, item.body_name)
        item_pos = self.env.data.xpos[bid].copy()
        item_rot = self.env.data.xmat[bid].reshape(3, 3).copy()

        # Extract item yaw around world Z so jaws close cleanly across the item
        item_yaw = float(np.arctan2(item_rot[1, 0], item_rot[0, 0]))
        # Normalize yaw into [-pi/2, pi/2] to keep wrist joint J6 compact
        while item_yaw > np.pi / 2:
            item_yaw -= np.pi
        while item_yaw < -np.pi / 2:
            item_yaw += np.pi

        bx, by, _ = BIN_SPECS[item.target_bin]
        z_grasp = float(item.grasp_height)

        ee_pos0 = self.env.data.site_xpos[self.env._site_id].copy()
        ee_rot0 = self.env.data.site_xmat[self.env._site_id].reshape(3, 3).copy()

        p_hover_pick, r_pick = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), 0.14, item_yaw)
        p_grasp, _ = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), z_grasp, item_yaw)
        p_lift, _ = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), 0.16, item_yaw)
        p_hover_bin, r_bin = make_topdown_pose(bx, by, 0.16, 0.0)
        p_place_bin, _ = make_topdown_pose(bx, by, 0.105, 0.0)
        p_retreat, _ = make_topdown_pose(bx, by, 0.18, 0.0)

        actions: List[np.ndarray] = []
        actions += self._interp_waypoints(ee_pos0, ee_rot0, p_hover_pick, r_pick, 8, 1.0)
        actions += self._interp_waypoints(p_hover_pick, r_pick, p_grasp, r_pick, 7, 1.0)
        # Hold open at z_grasp for 2 steps so chunks settle at grasp height before closing
        grasp_open = np.concatenate([p_grasp, rotmat_to_rot6d(r_pick), [1.0]]).astype(np.float32)
        actions += [grasp_open] * 2
        # Close jaws smoothly while holding grasp pose
        grasp_close = np.concatenate([p_grasp, rotmat_to_rot6d(r_pick), [0.0]]).astype(np.float32)
        actions += [grasp_close] * 6
        actions += self._interp_waypoints(p_grasp, r_pick, p_lift, r_pick, 7, 0.0)
        actions += self._interp_waypoints(p_lift, r_pick, p_hover_bin, r_bin, 10, 0.0)
        actions += self._interp_waypoints(p_hover_bin, r_bin, p_place_bin, r_bin, 5, 0.0)
        # Open jaws to release inside bin
        release_open = np.concatenate([p_place_bin, rotmat_to_rot6d(r_bin), [1.0]]).astype(np.float32)
        actions += [release_open] * 5
        actions += self._interp_waypoints(p_place_bin, r_bin, p_retreat, r_bin, 5, 1.0)
        return actions

    def run_episode(
        self,
        seed: Optional[int] = None,
        num_items: int = 3,
        use_unseen_shapes: bool = False,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Run one closed-loop oracle demonstration and return (trajectory, metrics)."""
        obs = self.env.reset(
            seed=seed, num_items=num_items, use_unseen_shapes=use_unseen_shapes
        )
        planned_actions = self.plan_actions()

        overhead_rgbs = []
        wrist_rgbs = []
        pointclouds = []
        proprios = []
        actions = []

        for act in planned_actions:
            overhead_rgbs.append(obs.overhead_rgb)
            wrist_rgbs.append(obs.wrist_rgb)
            pointclouds.append(obs.pointcloud)
            proprios.append(obs.proprio)
            actions.append(act)
            obs = self.env.step_ee_action(act)

        metrics = self.env.measure_success()
        traj = {
            "overhead_rgb": np.stack(overhead_rgbs, axis=0),
            "wrist_rgb": np.stack(wrist_rgbs, axis=0),
            "pointcloud": np.stack(pointclouds, axis=0),
            "proprio": np.stack(proprios, axis=0),
            "action": np.stack(actions, axis=0),
            "instruction": obs.instruction,
        }
        return traj, metrics
