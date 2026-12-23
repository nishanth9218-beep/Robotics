"""MuJoCo Studio ViewerPlugin (Dear ImGui controls for VLA Arm Manipulation)."""

from __future__ import annotations

import os
import pathlib

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent

SAMPLE_COMMANDS = (
    "pick up the red l-bracket and place it in the red bin",
    "grab the green stepped wedge and sort it into the center tray",
    "take the blue irregular item and put it in the right basket",
    "pick the red jagged rock and place it in the red bin",
)


class ViewerPlugin(plugin.ViewerPlugin):
    """Dear ImGui panel for VLA instruction control & domain randomization."""

    seed: int = 42
    num_items: int = 3
    use_unseen_shapes: bool = False
    object_scale: float = 1.0
    lighting_preset: str = "nominal"
    custom_instruction: str = ""
    telemetry: user_messages.VlaTelemetry = user_messages.VlaTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.VlaTelemetry) -> None:
        self.telemetry = snapshot
        if not self.custom_instruction and snapshot.instruction:
            self.custom_instruction = snapshot.instruction

    def _send_scene_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.SceneConfig(
                seed=self.seed,
                num_items=self.num_items,
                use_unseen_shapes=self.use_unseen_shapes,
                object_scale=self.object_scale,
                lighting_preset=self.lighting_preset,
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "VLA 6-DOF Arm Manipulation###VlaArmWindow", self.window_open
        )
        try:
            if not expanded:
                return

            t = self.telemetry
            imgui.TextUnformatted(f"Mode: {t.mode} | Status: {t.status_msg}")
            imgui.TextUnformatted(
                f"Sim t={t.sim_time:.2f}s | Step {t.step_idx}/{t.total_steps} | "
                f"Bin dist: {t.dist_to_bin_m*100:.1f} cm | Success: {t.success}"
            )
            imgui.Separator()

            # Scene Configuration
            changed = False
            s_changed, seed = imgui.InputInt("Seed", self.seed)
            if s_changed:
                self.seed = max(0, seed)
                changed = True
            n_changed, n_items = imgui.SliderInt("Objects", self.num_items, 1, 3)
            if n_changed:
                self.num_items = n_items
                changed = True
            u_changed, self.use_unseen_shapes = imgui.Checkbox(
                "Unseen Irregular Shapes", self.use_unseen_shapes
            )
            sc_changed, self.object_scale = imgui.SliderFloat(
                "Object Scale", self.object_scale, 0.8, 1.2
            )
            if changed or u_changed or sc_changed:
                self._send_scene_config()

            if imgui.Button("Reset / Randomize Scene"):
                self.seed += 1
                self.custom_instruction = ""
                self._send_scene_config()

            imgui.Separator()
            imgui.TextUnformatted("Sim-to-Real Lighting Randomization:")
            for label, preset in (
                ("Nominal", "nominal"),
                ("Dim", "dim_warehouse"),
                ("Harsh Warm", "harsh_warm"),
                ("Cool Spot", "cool_spotlight"),
                ("Randomize!", "random"),
            ):
                if imgui.Button(label):
                    self.lighting_preset = preset
                    self.viewer.send_to_sim(user_messages.LightingEvent(preset=preset))
                imgui.SameLine()
            imgui.NewLine()

            imgui.Separator()
            imgui.TextUnformatted("Natural Language Command:")
            _, self.custom_instruction = imgui.InputText(
                "##InstructionInput", self.custom_instruction, 256
            )
            if imgui.Button("Run Oracle IK"):
                self.viewer.send_to_sim(
                    user_messages.CommandEvent(
                        mode="oracle", instruction=self.custom_instruction
                    )
                )
            imgui.SameLine()
            if imgui.Button("Run Trained VLA" if t.vla_ready else "Run VLA (No Ckpt)"):
                self.viewer.send_to_sim(
                    user_messages.CommandEvent(
                        mode="vla", instruction=self.custom_instruction
                    )
                )
            imgui.SameLine()
            if imgui.Button("Run System 2 Planner"):
                self.viewer.send_to_sim(
                    user_messages.CommandEvent(
                        mode="sys2", instruction=self.custom_instruction
                    )
                )
            imgui.SameLine()
            if imgui.Button("Home"):
                self.viewer.send_to_sim(user_messages.CommandEvent(mode="home"))
            imgui.SameLine()
            if imgui.Button("Stop"):
                self.viewer.send_to_sim(user_messages.CommandEvent(mode="stop"))

            imgui.Separator()
            if imgui.Button("Bake to scene.xml"):
                self.viewer.send_to_sim(user_messages.BakeEvent())
        finally:
            imgui.End()
