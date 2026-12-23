"""Viewer-side Dear ImGui Studio plugin for Humanoid Whole-Body Teleoperation."""

from __future__ import annotations

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
import numpy as np

imgui = app_plugins.imgui

INPUT_SOURCES = ("synthetic", "quest3_webxr", "webcam")
SYNTH_PRESETS = (
    "far_forward_reach",
    "squat_and_pick",
    "cross_arm_collision_test",
    "dual_arm_wave",
    "bimanual_box_carry",
)


def _make_marker_geom(pos: tuple[float, ...], radius: float, rgba: tuple[float, float, float, float]) -> mujoco.MjvGeom:
  g = mujoco.MjvGeom()
  mujoco.mjv_initGeom(
      g,
      mujoco.mjtGeom.mjGEOM_SPHERE,
      np.array([radius, 0.0, 0.0], dtype=np.float64),
      np.array(pos, dtype=np.float64),
      np.eye(3, dtype=np.float64).ravel(),
      np.array(rgba, dtype=np.float32),
  )
  return g


class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive teleop, balance QP, self-collision, and dataset export panel."""

  source_idx: int = 0
  preset_idx: int = 0
  enable_balance_qp: bool = True
  enable_self_collision: bool = True
  operator_arm_scale: float = 1.0
  teleop_active: bool = True
  show_markers: bool = True
  window_open: bool = True
  telemetry: user_messages.TeleopTelemetrySnapshot = user_messages.TeleopTelemetrySnapshot()

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.TeleopTelemetrySnapshot) -> None:
    self.telemetry = snapshot

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    if not self.show_markers or self.viewer is None:
      return
    t = self.telemetry
    # Render live CoM (cyan), Capture Point (gold), and wrist IK targets (coral)
    self.viewer.extra_geoms.extend([
        _make_marker_geom((t.com_xy[0], t.com_xy[1], 0.015), 0.024, (0.15, 0.85, 0.90, 0.85)),
        _make_marker_geom((t.capture_point_xy[0], t.capture_point_xy[1], 0.018), 0.022, (0.95, 0.80, 0.15, 0.90)),
        _make_marker_geom(t.left_wrist_target, 0.025, (0.95, 0.30, 0.25, 0.70)),
        _make_marker_geom(t.right_wrist_target, 0.025, (0.95, 0.30, 0.25, 0.70)),
    ])

  def _send_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.TeleopConfig(
            input_source=INPUT_SOURCES[self.source_idx],
            preset=SYNTH_PRESETS[self.preset_idx],
            enable_balance_qp=self.enable_balance_qp,
            enable_self_collision=self.enable_self_collision,
            operator_arm_scale=self.operator_arm_scale,
            teleop_active=self.teleop_active,
        )
    )

  def _send_action(self, action: str) -> None:
    self.viewer.send_to_sim(user_messages.TeleopActionEvent(action=action))

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        "Humanoid Whole-Body Teleop###HumanoidTeleopWindow", self.window_open
    )
    try:
      if not expanded:
        return

      t = self.telemetry
      sla_ok = t.total_latency_ms < 25.0
      imgui.TextUnformatted(
          f"Control Latency: {t.total_latency_ms:.2f} ms  ({'<25ms SLA OK' if sla_ok else 'OVER SLA'})"
      )
      imgui.TextUnformatted(
          f"  Retarget IK: {t.retarget_latency_ms:.2f} ms | Balance QP: {t.balance_qp_latency_ms:.2f} ms"
      )
      imgui.TextUnformatted(
          f"Balance: {'STABLE' if t.is_balanced else 'TIPPED'}  |  Support Margin: {t.support_margin_m * 100.0:.1f} cm"
      )
      imgui.TextUnformatted(
          f"Self-Collision Min Dist: {t.min_self_dist_m * 100.0:.1f} cm"
      )
      imgui.TextUnformatted(
          f"Wrist Err L/R: {t.left_wrist_err_m * 100.0:.1f} / {t.right_wrist_err_m * 100.0:.1f} cm"
      )
      imgui.Separator()

      flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
      changed = False
      if imgui.BeginTable("##teleop_controls", 2, flags):
        imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
        imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Input Source:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c1, self.source_idx = imgui.Combo("##source", self.source_idx, list(INPUT_SOURCES))
        changed = changed or c1

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Motion Preset:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c2, self.preset_idx = imgui.Combo("##preset", self.preset_idx, list(SYNTH_PRESETS))
        changed = changed or c2

        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.AlignTextToFramePadding()
        imgui.TextUnformatted("Human Arm Scale:")
        imgui.TableNextColumn()
        imgui.SetNextItemWidth(-1)
        c3, self.operator_arm_scale = imgui.SliderFloat("##arm_scale", self.operator_arm_scale, 0.75, 1.30)
        changed = changed or c3

        imgui.EndTable()

      c4, self.teleop_active = imgui.Checkbox("Enable Real-Time Teleop###TeleopActive", self.teleop_active)
      c5, self.enable_balance_qp = imgui.Checkbox("Whole-Body Balance QP###BalanceQP", self.enable_balance_qp)
      imgui.SetItemTooltip(
          "Toggle off during far_forward_reach to see the\n"
          "uncompensated humanoid tip forward onto its face."
      )
      c6, self.enable_self_collision = imgui.Checkbox("Self-Collision CBF Avoidance###SelfCollision", self.enable_self_collision)
      _, self.show_markers = imgui.Checkbox("Show CoM / Capture Point / Wrist Markers###Markers", self.show_markers)

      if changed or c4 or c5 or c6:
        self._send_config()

      if imgui.Button("Reset Standing Pose###ResetPoseBtn"):
        self._send_action("reset_pose")

      if INPUT_SOURCES[self.source_idx] == "quest3_webxr":
        imgui.TextUnformatted(f"Quest 3 WebSocket ws://0.0.0.0:8765 | clients={t.quest3_clients} pkts={t.quest3_packets}")
      elif INPUT_SOURCES[self.source_idx] == "webcam":
        imgui.TextUnformatted(f"Webcam Status: {t.webcam_status}")

      imgui.Separator()
      if not t.is_recording:
        if imgui.Button("Start Recording Episode###StartRecBtn"):
          self._send_action("start_record")
      else:
        if imgui.Button(f"Stop Recording ({t.active_frames} frames)###StopRecBtn"):
          self._send_action("stop_record")
      imgui.SameLine()
      if imgui.Button(f"Export HDF5 + LeRobot ({t.saved_episodes} eps)###ExportBtn"):
        self._send_action("export_datasets")

      if t.last_export_msg:
        imgui.TextUnformatted(t.last_export_msg)
    finally:
      imgui.End()
