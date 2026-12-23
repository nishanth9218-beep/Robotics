"""Simulation-side MuJoCo Studio plugin for Humanoid Whole-Body Teleoperation."""

from __future__ import annotations

import pathlib
import sys

# Ensure humanoid_teleop/src is importable when launched via studiod.py
_WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _WORKSPACE_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
  sys.path.insert(0, str(_SRC_DIR))

import messages as user_messages  # noqa: E402
import mujoco  # noqa: E402
from mujoco.studio import messages  # noqa: E402
from mujoco.studio import plugin  # noqa: E402

from humanoid_teleop.dataset import (  # noqa: E402
    DatasetRecorder,
    export_episodes_hdf5,
    export_episodes_lerobot,
)
from humanoid_teleop.inputs import (  # noqa: E402
    Quest3WebSocketBridge,
    SyntheticHumanGenerator,
    WebcamPoseTracker,
)
from humanoid_teleop.pipeline import HumanoidTeleopPipeline  # noqa: E402
from humanoid_teleop.scene import build_teleop_scene_spec, reset_to_standing_pose  # noqa: E402
from humanoid_teleop.types import HumanLimbCalibration, PipelineTelemetry  # noqa: E402


class SimPlugin(plugin.SimPlugin):
  """Drives the humanoid teleop, retargeting, QP balance, and dataset export."""

  input_source: str = "synthetic"
  preset: str = "far_forward_reach"
  enable_balance_qp: bool = True
  enable_self_collision: bool = True
  operator_arm_scale: float = 1.0
  teleop_active: bool = True
  quest3_port: int = 8765

  pipeline: HumanoidTeleopPipeline | None = None
  recorder: DatasetRecorder | None = None
  synth_gen: SyntheticHumanGenerator | None = None
  quest3_bridge: Quest3WebSocketBridge | None = None
  webcam_tracker: WebcamPoseTracker | None = None

  _substep_counter: int = 0
  _last_tel: PipelineTelemetry | None = None
  _last_lw_target: tuple[float, float, float] = (0.25, 0.21, 1.05)
  _last_rw_target: tuple[float, float, float] = (0.25, -0.21, 1.05)
  _last_export_msg: str = ""

  def _rebuild_generator(self) -> None:
    calib = HumanLimbCalibration(
        upper_arm_length=0.30 * self.operator_arm_scale,
        forearm_length=0.27 * self.operator_arm_scale,
    )
    self.synth_gen = SyntheticHumanGenerator(preset=self.preset, calibration=calib)

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    spec, watched = build_teleop_scene_spec(include_workbench=True)
    self.handle.set_model(spec, watch=watched)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    reset_to_standing_pose(event.model, event.data)
    self.pipeline = HumanoidTeleopPipeline(
        model=event.model,
        data=event.data,
        control_dt=0.02,
        enable_balance_qp=self.enable_balance_qp,
        enable_self_collision=self.enable_self_collision,
    )
    if self.recorder is not None:
      self.recorder.close()
    self.recorder = DatasetRecorder(event.model, fps=50)
    self._rebuild_generator()
    self._substep_counter = 0
    self._last_tel = None

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_reset(self, event: messages.ResetEvent) -> None:
    del event
    if self.pipeline is not None:
      self.pipeline.reset()
      self._substep_counter = 0

  @messages.handler
  def on_teleop_config(self, snapshot: user_messages.TeleopConfig) -> None:
    prev_source = self.input_source
    self.input_source = snapshot.input_source
    self.preset = snapshot.preset
    self.enable_balance_qp = snapshot.enable_balance_qp
    self.enable_self_collision = snapshot.enable_self_collision
    self.operator_arm_scale = snapshot.operator_arm_scale
    self.teleop_active = snapshot.teleop_active
    self.quest3_port = snapshot.quest3_port

    if self.pipeline is not None:
      self.pipeline.enable_balance_qp = self.enable_balance_qp
      self.pipeline.enable_self_collision = self.enable_self_collision
    self._rebuild_generator()

    if self.input_source == "quest3_webxr" and self.quest3_bridge is None:
      self.quest3_bridge = Quest3WebSocketBridge(port=self.quest3_port)
      self.quest3_bridge.start()
    elif prev_source == "quest3_webxr" and self.input_source != "quest3_webxr" and self.quest3_bridge is not None:
      self.quest3_bridge.stop()
      self.quest3_bridge = None

    if self.input_source == "webcam" and self.webcam_tracker is None:
      self.webcam_tracker = WebcamPoseTracker()
      self.webcam_tracker.start()
    elif prev_source == "webcam" and self.input_source != "webcam" and self.webcam_tracker is not None:
      self.webcam_tracker.stop()
      self.webcam_tracker = None

  @messages.handler
  def on_teleop_action(self, event: user_messages.TeleopActionEvent) -> None:
    if event.action == "reset_pose" and self.pipeline is not None:
      self.pipeline.reset()
      self._substep_counter = 0
    elif event.action == "start_record" and self.recorder is not None:
      self.recorder.start_episode(task_name=self.preset, source=self.input_source)
    elif event.action == "stop_record" and self.recorder is not None:
      ep = self.recorder.finish_episode(keep_only_clean=False)
      if ep is not None:
        self._last_export_msg = f"Captured ep #{len(self.recorder.episodes)} ({ep.num_frames} frames, clean={ep.is_clean})"
    elif event.action == "export_datasets" and self.recorder is not None:
      if self.recorder.is_recording:
        self.recorder.finish_episode(keep_only_clean=False)
      if not self.recorder.episodes:
        self._last_export_msg = "No recorded episodes to export yet."
        return
      out_dir = _WORKSPACE_ROOT / "exports"
      hdf5_path = export_episodes_hdf5(self.recorder.episodes, out_dir / "teleop_dataset.hdf5")
      lerobot_dir = export_episodes_lerobot(self.recorder.episodes, out_dir / "lerobot_dataset")
      self._last_export_msg = f"Exported {len(self.recorder.episodes)} eps -> {hdf5_path.name} & {lerobot_dir.name}/"

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if not self.teleop_active or self.pipeline is None:
      return
    # Run retargeting + Whole-Body Balance QP at 50 Hz (every 10 steps at 2 ms dt)
    if self._substep_counter % 10 == 0:
      frame = None
      if self.input_source == "quest3_webxr" and self.quest3_bridge is not None:
        frame = self.quest3_bridge.get_latest_frame()
      elif self.input_source == "webcam" and self.webcam_tracker is not None:
        frame = self.webcam_tracker.get_latest_frame()
      if frame is None:
        if self.synth_gen is None:
          self._rebuild_generator()
        frame = self.synth_gen.sample(float(event.data.time))

      retargeted = self.pipeline.retargeter.solve(
          frame,
          event.data,
          enable_self_collision=self.enable_self_collision,
      )
      self._last_lw_target = tuple(float(v) for v in retargeted.left_wrist_target)
      self._last_rw_target = tuple(float(v) for v in retargeted.right_wrist_target)
      ctrl, qp_ms, bal_info = self.pipeline.balance_qp.solve(
          event.data,
          retargeted,
          enable_balance_qp=self.enable_balance_qp,
      )
      event.data.ctrl[self.pipeline.act_ids_51] = ctrl

      l_err = float(
          mujoco.mju_dist3(
              retargeted.left_wrist_target,
              event.data.site_xpos[self.pipeline.sid_l_wrist],
          )
      )
      r_err = float(
          mujoco.mju_dist3(
              retargeted.right_wrist_target,
              event.data.site_xpos[self.pipeline.sid_r_wrist],
          )
      )
      min_sd, _ = self.pipeline.retargeter.compute_min_self_distance(event.data)
      total_ms = retargeted.retarget_latency_ms + qp_ms
      self._last_tel = PipelineTelemetry(
          timestamp_s=float(event.data.time),
          total_latency_ms=total_ms,
          retarget_latency_ms=retargeted.retarget_latency_ms,
          balance_qp_latency_ms=qp_ms,
          physics_step_ms=0.0,
          com_xy=bal_info["com_xy"],
          zmp_xy=bal_info["zmp_xy"],
          capture_point_xy=bal_info["capture_point_xy"],
          support_margin_m=float(bal_info["support_margin_m"]),
          min_self_collision_dist_m=float(min_sd),
          left_wrist_err_m=l_err,
          right_wrist_err_m=r_err,
          is_balanced=bool(bal_info["is_balanced"]),
          balance_qp_enabled=self.enable_balance_qp,
          self_collision_enabled=self.enable_self_collision,
      )
      if self.recorder is not None and self.recorder.is_recording:
        self.recorder.record_step(event.data, self._last_tel)

    self._substep_counter += 1

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    if self._last_tel is None:
      return
    t = self._last_tel
    q3_stats = self.quest3_bridge.stats if self.quest3_bridge is not None else {"clients": 0, "packets": 0}
    self.handle.send_to_viewer(
        user_messages.TeleopTelemetrySnapshot(
            sim_time_s=float(event.data.time),
            total_latency_ms=t.total_latency_ms,
            retarget_latency_ms=t.retarget_latency_ms,
            balance_qp_latency_ms=t.balance_qp_latency_ms,
            support_margin_m=t.support_margin_m,
            min_self_dist_m=t.min_self_collision_dist_m,
            left_wrist_err_m=t.left_wrist_err_m,
            right_wrist_err_m=t.right_wrist_err_m,
            is_balanced=t.is_balanced,
            com_xy=(float(t.com_xy[0]), float(t.com_xy[1])),
            zmp_xy=(float(t.zmp_xy[0]), float(t.zmp_xy[1])),
            capture_point_xy=(float(t.capture_point_xy[0]), float(t.capture_point_xy[1])),
            left_wrist_target=self._last_lw_target,
            right_wrist_target=self._last_rw_target,
            is_recording=bool(self.recorder and self.recorder.is_recording),
            active_frames=self.recorder.active_frames if self.recorder else 0,
            saved_episodes=len(self.recorder.episodes) if self.recorder else 0,
            quest3_clients=q3_stats.get("connected_clients", 0),
            quest3_packets=q3_stats.get("packets_received", 0),
            webcam_status=self.webcam_tracker.status if self.webcam_tracker else "idle",
            last_export_msg=self._last_export_msg,
        )
    )

  @messages.handler
  def on_exit(self, event: messages.ExitEvent) -> None:
    del event
    if self.quest3_bridge is not None:
      self.quest3_bridge.stop()
      self.quest3_bridge = None
    if self.webcam_tracker is not None:
      self.webcam_tracker.stop()
      self.webcam_tracker = None
    if self.recorder is not None:
      self.recorder.close()
      self.recorder = None
