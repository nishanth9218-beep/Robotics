"""MuJoCo Studio SimPlugin for live 6-DOF VLA robotic arm manipulation.

Builds the scene in Python via MjSpec, supports live lighting domain
randomization, Oracle IK pick-sort-and-place demos, and closed-loop
PointCloudVLA policy inference with hot-reload support.
"""

from __future__ import annotations

import os
import pathlib
import sys
from typing import List, Optional

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

# Ensure parent repo root is importable when launched from inside vla_arm/
_THIS_DIR = pathlib.Path(os.path.abspath(__file__)).parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vla_arm.domain_randomization import DomainRandomizer
from vla_arm.env import Observation, rot6d_to_rotmat, rotmat_to_rot6d
from vla_arm.kinematics import ArmIKSolver, make_topdown_pose
from vla_arm.planner import System2VLAController
from vla_arm.pointcloud import (
    camera_extrinsics_opencv,
    camera_intrinsics,
    fuse_multiview_pointcloud,
)
from vla_arm.scene_builder import (
    ARM_JOINT_NAMES,
    BIN_SPECS,
    GRIPPER_CLOSED,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN,
    Q_HOME,
    SceneMeta,
    build_scene_spec,
)


SCENE_XML = str(_THIS_DIR / "scene.xml")
DEFAULT_CKPT = _THIS_DIR / "checkpoints" / "vla_best.pt"


class SimPlugin(plugin.SimPlugin):
    """Simulation-thread Studio plugin driving the 6-DOF VLA sorting scene."""

    seed: int = 42
    num_items: int = 3
    use_unseen_shapes: bool = False
    object_scale: float = 1.0
    lighting_preset: str = "nominal"

    mode: str = "idle"
    active_instruction: str = ""
    status_msg: str = "Ready"

    spec: Optional[mujoco.MjSpec] = None
    meta: Optional[SceneMeta] = None
    ik: Optional[ArmIKSolver] = None
    randomizer: Optional[DomainRandomizer] = None
    reset_requested: bool = False

    # Control state (20 Hz action execution = every 25 physics steps at dt=0.002s)
    substeps_per_action: int = 25
    substep_counter: int = 0
    action_queue: Optional[List[np.ndarray]] = None
    step_idx: int = 0
    total_steps: int = 58
    q_start: Optional[np.ndarray] = None
    q_target: Optional[np.ndarray] = None
    grip_cmd: float = GRIPPER_OPEN

    # Lazy VLA policy & offscreen renderer
    vla_runner: object = None
    sys2_controller: object = None
    renderer: Optional[mujoco.Renderer] = None
    arm_qpos_idx: Optional[np.ndarray] = None
    grip_qpos_idx: Optional[np.ndarray] = None
    site_id: int = -1

    def _ensure_helpers(self) -> None:
        if self.randomizer is None:
            self.randomizer = DomainRandomizer(seed=self.seed)

    def _close_renderer(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None

    def build_spec(self) -> mujoco.MjSpec:
        self._ensure_helpers()
        spec, meta = build_scene_spec(
            seed=self.seed,
            num_items=self.num_items,
            use_unseen_shapes=self.use_unseen_shapes,
            object_scale=self.object_scale,
            camera_res=(96, 128),
        )
        self.meta = meta
        self.active_instruction = meta.instruction
        return spec

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self._close_renderer()
        self.spec = self.build_spec()
        self.handle.set_model(self.spec)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._ensure_helpers()
        assert self.randomizer is not None
        model, data = event.model, event.data
        self.ik = ArmIKSolver(model)
        self.arm_qpos_idx = np.array(
            [
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
                for jn in ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.grip_qpos_idx = np.array(
            [
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
                for jn in GRIPPER_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")

        if self.reset_requested:
            self.reset_requested = False
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)

        self.randomizer.apply_lighting_preset(model, self.lighting_preset)
        self.q_start = Q_HOME.copy()
        self.q_target = Q_HOME.copy()
        self.grip_cmd = GRIPPER_OPEN
        self.mode = "idle"
        self.action_queue = None
        self.step_idx = 0
        self.substep_counter = 0
        self.status_msg = "Scene ready"

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
        self.seed = snapshot.seed
        self.num_items = snapshot.num_items
        self.use_unseen_shapes = snapshot.use_unseen_shapes
        self.object_scale = snapshot.object_scale
        self.lighting_preset = snapshot.lighting_preset
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_lighting_event(self, event: user_messages.LightingEvent) -> None:
        self._ensure_helpers()
        assert self.randomizer is not None
        self.lighting_preset = event.preset
        if self.handle.model is not None:
            snap = self.randomizer.apply_lighting_preset(self.handle.model, event.preset)
            self.status_msg = f"Lighting: {snap.preset}"

    @messages.handler
    def on_bake(self, event: user_messages.BakeEvent) -> None:
        del event
        if self.spec is None:
            return
        with open(SCENE_XML, "w", encoding="utf-8") as f:
            f.write(self.spec.to_xml())
        self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

    def _plan_oracle_actions(self, model: mujoco.MjModel, data: mujoco.MjData) -> List[np.ndarray]:
        assert self.meta is not None
        item = self.meta.target_item
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item.body_name)
        item_pos = data.xpos[bid].copy()
        item_rot = data.xmat[bid].reshape(3, 3).copy()
        item_yaw = float(np.arctan2(item_rot[1, 0], item_rot[0, 0]))
        while item_yaw > np.pi / 2:
            item_yaw -= np.pi
        while item_yaw < -np.pi / 2:
            item_yaw += np.pi

        bx, by, _ = BIN_SPECS[item.target_bin]
        ee_pos0 = data.site_xpos[self.site_id].copy()
        ee_rot0 = data.site_xmat[self.site_id].reshape(3, 3).copy()

        p_hover, r_pick = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), 0.14, item_yaw)
        p_grasp, _ = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), float(item.grasp_height), item_yaw)
        p_lift, _ = make_topdown_pose(float(item_pos[0]), float(item_pos[1]), 0.16, item_yaw)
        p_hbin, r_bin = make_topdown_pose(bx, by, 0.16, 0.0)
        p_pbin, _ = make_topdown_pose(bx, by, 0.105, 0.0)
        p_ret, _ = make_topdown_pose(bx, by, 0.18, 0.0)

        def interp(p0, r0, p1, r1, n, g):
            r0_6, r1_6 = rotmat_to_rot6d(r0), rotmat_to_rot6d(r1)
            out = []
            for i in range(1, n + 1):
                a = i / n
                p = (1.0 - a) * p0 + a * p1
                r = rot6d_to_rotmat((1.0 - a) * r0_6 + a * r1_6)
                out.append(np.concatenate([p, rotmat_to_rot6d(r), [g]]).astype(np.float32))
            return out

        acts: List[np.ndarray] = []
        acts += interp(ee_pos0, ee_rot0, p_hover, r_pick, 8, 1.0)
        acts += interp(p_hover, r_pick, p_grasp, r_pick, 7, 1.0)
        acts += [np.concatenate([p_grasp, rotmat_to_rot6d(r_pick), [1.0]]).astype(np.float32)] * 2
        acts += [np.concatenate([p_grasp, rotmat_to_rot6d(r_pick), [0.0]]).astype(np.float32)] * 6
        acts += interp(p_grasp, r_pick, p_lift, r_pick, 7, 0.0)
        acts += interp(p_lift, r_pick, p_hbin, r_bin, 10, 0.0)
        acts += interp(p_hbin, r_bin, p_pbin, r_bin, 5, 0.0)
        acts += [np.concatenate([p_pbin, rotmat_to_rot6d(r_bin), [1.0]]).astype(np.float32)] * 5
        acts += interp(p_pbin, r_bin, p_ret, r_bin, 5, 1.0)
        return acts

    def _ensure_vla_ready(self, model: mujoco.MjModel) -> bool:
        if not DEFAULT_CKPT.exists():
            self.status_msg = f"No checkpoint at {DEFAULT_CKPT.name}"
            return False
        if self.vla_runner is None:
            from vla_arm.evaluate_vla import VLAPolicyRunner

            self.vla_runner = VLAPolicyRunner(DEFAULT_CKPT)
        if self.sys2_controller is None:
            self.sys2_controller = System2VLAController(self.vla_runner)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(model, height=96, width=128)
        return True

    def _capture_obs(self, model: mujoco.MjModel, data: mujoco.MjData) -> Observation:
        assert self.renderer is not None and self.arm_qpos_idx is not None and self.grip_qpos_idx is not None
        views = []
        rgbs = {}
        for cname in ("overhead_cam", "wrist_cam"):
            self.renderer.disable_depth_rendering()
            self.renderer.update_scene(data, camera=cname)
            rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(data, camera=cname)
            depth = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()
            K = camera_intrinsics(model, cname, 128, 96)
            T = camera_extrinsics_opencv(model, data, cname)
            views.append((rgb, depth, K, T))
            rgbs[cname] = rgb

        pcd = fuse_multiview_pointcloud(views, num_points=256)
        q_arm = data.qpos[self.arm_qpos_idx].astype(np.float32)
        ee_pos = data.site_xpos[self.site_id].astype(np.float32)
        ee_rot6d = rotmat_to_rot6d(data.site_xmat[self.site_id].reshape(3, 3))
        grip_m = float(np.mean(data.qpos[self.grip_qpos_idx]))
        grip_norm = np.array(
            [np.clip((grip_m - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED), 0.0, 1.0)],
            dtype=np.float32,
        )
        proprio = np.concatenate([q_arm, ee_pos, ee_rot6d, grip_norm])
        return Observation(
            overhead_rgb=rgbs["overhead_cam"],
            wrist_rgb=rgbs["wrist_cam"],
            pointcloud=pcd,
            proprio=proprio,
            instruction=self.active_instruction,
        )

    @messages.handler
    def on_command(self, event: user_messages.CommandEvent) -> None:
        model, data = self.handle.model, self.handle.data
        if model is None or data is None:
            return
        if event.instruction.strip():
            self.active_instruction = event.instruction.strip()

        if event.mode == "stop":
            self.mode = "idle"
            self.action_queue = None
            self.status_msg = "Stopped"
            return

        if event.mode == "home":
            self.mode = "home"
            self.q_start = data.ctrl[:6].copy()
            self.q_target = Q_HOME.copy()
            self.grip_cmd = GRIPPER_OPEN
            self.substep_counter = 0
            self.status_msg = "Returning home"
            return

        if event.mode == "oracle":
            self.action_queue = self._plan_oracle_actions(model, data)
            self.total_steps = len(self.action_queue)
            self.step_idx = 0
            self.substep_counter = 0
            self.mode = "oracle"
            self.status_msg = "Running Oracle IK"
            return

        if event.mode == "vla":
            try:
                if not self._ensure_vla_ready(model):
                    return
                self.vla_runner.reset()  # type: ignore[attr-defined]
                self.step_idx = 0
                self.total_steps = 58
                self.substep_counter = 0
                self.mode = "vla"
                self.status_msg = "Running PointCloudVLA"
            except Exception as exc:
                self.mode = "idle"
                self.status_msg = f"VLA init error: {exc}"
            return

        if event.mode == "sys2":
            try:
                if not self._ensure_vla_ready(model):
                    return
                obs0 = self._capture_obs(model, data)
                goals = self.sys2_controller.reset(self.active_instruction, obs0)  # type: ignore[attr-defined]
                self.step_idx = 0
                self.total_steps = max(58, 58 * len(goals))
                self.substep_counter = 0
                self.mode = "sys2"
                self.status_msg = f"System 2: {len(goals)} sub-goals"
            except Exception as exc:
                self.mode = "idle"
                self.status_msg = f"System 2 error: {exc}"

    def _apply_ee_target(self, model: mujoco.MjModel, data: mujoco.MjData, action_10d: np.ndarray) -> None:
        assert self.ik is not None and self.arm_qpos_idx is not None
        pos = np.clip(action_10d[:3].astype(np.float64), [0.14, -0.44, 0.006], [0.56, 0.44, 0.34])
        rot = rot6d_to_rotmat(action_10d[3:9])
        grip_norm = float(np.clip(action_10d[9], 0.0, 1.0))
        self.grip_cmd = GRIPPER_CLOSED + grip_norm * (GRIPPER_OPEN - GRIPPER_CLOSED)

        q_cur = data.qpos[self.arm_qpos_idx].copy()
        ik_res = self.ik.solve(pos, rot, q_seed=q_cur, max_iters=60)
        q_next = ik_res.q
        q_prev = data.ctrl[:6].copy()
        delta = q_next - q_prev
        max_d = float(np.max(np.abs(delta)))
        if max_d > 0.28:
            q_next = q_prev + delta * (0.28 / max_d)
        self.q_start = q_prev
        self.q_target = q_next

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        model, data = event.model, event.data
        if self.mode == "idle":
            return

        if self.substep_counter == 0:
            if self.mode == "oracle":
                if self.action_queue and self.step_idx < len(self.action_queue):
                    self._apply_ee_target(model, data, self.action_queue[self.step_idx])
                    self.step_idx += 1
                else:
                    self.mode = "idle"
                    self.status_msg = "Oracle finished"
                    return
            elif self.mode == "vla":
                if self.step_idx < self.total_steps:
                    obs = self._capture_obs(model, data)
                    act = self.vla_runner.act(obs)  # type: ignore[attr-defined]
                    self._apply_ee_target(model, data, act)
                    self.step_idx += 1
                else:
                    self.mode = "idle"
                    self.status_msg = "VLA rollout finished"
                    return
            elif self.mode == "sys2":
                if self.step_idx < self.total_steps:
                    obs = self._capture_obs(model, data)
                    act, active_goal, all_done = self.sys2_controller.step(obs)  # type: ignore[attr-defined]
                    self._apply_ee_target(model, data, act)
                    self.step_idx += 1
                    if active_goal is not None:
                        self.status_msg = f"Sys2 [{active_goal.target_color}->{active_goal.target_bin_phrase}]"
                    if all_done:
                        self.mode = "idle"
                        self.status_msg = "System 2 finished"
                        return
                else:
                    self.mode = "idle"
                    self.status_msg = "System 2 finished"
                    return
            elif self.mode == "home":
                if self.step_idx >= 1:
                    self.mode = "idle"
                    self.status_msg = "At home pose"
                    return
                self.step_idx += 1

        if self.q_start is not None and self.q_target is not None:
            alpha = (self.substep_counter + 1) / self.substeps_per_action
            data.ctrl[:6] = (1.0 - alpha) * self.q_start + alpha * self.q_target
            data.ctrl[6] = self.grip_cmd
            data.ctrl[7] = self.grip_cmd

        self.substep_counter = (self.substep_counter + 1) % self.substeps_per_action

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        model, data = event.model, event.data
        dist_m = 0.0
        success = False
        if self.meta is not None:
            item = self.meta.target_item
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item.body_name)
            if bid >= 0:
                p = data.xpos[bid]
                bx, by, _ = BIN_SPECS[item.target_bin]
                dist_m = float(np.hypot(p[0] - bx, p[1] - by))
                success = (
                    abs(p[0] - bx) <= 0.082
                    and abs(p[1] - by) <= 0.082
                    and 0.0 <= float(p[2]) <= 0.075
                )

        self.handle.send_to_viewer(
            user_messages.VlaTelemetry(
                seed=self.seed,
                sim_time=float(data.time),
                mode=self.mode,
                instruction=self.active_instruction,
                lighting_preset=self.lighting_preset,
                step_idx=self.step_idx,
                total_steps=self.total_steps,
                dist_to_bin_m=dist_m,
                success=success,
                vla_ready=DEFAULT_CKPT.exists(),
                status_msg=self.status_msg,
            )
        )
