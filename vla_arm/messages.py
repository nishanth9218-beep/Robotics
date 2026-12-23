"""Shared MuJoCo Studio messages between sim_plugin.py and viewer_plugin.py."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
    """UI -> sim: scene parameters; changes rebuild the scene."""

    seed: int = 42
    num_items: int = 3
    use_unseen_shapes: bool = False
    object_scale: float = 1.0
    lighting_preset: str = "nominal"


@dataclasses.dataclass(frozen=True)
class LightingEvent(messages.Event):
    """UI -> sim: apply a lighting preset or extreme randomization live."""

    preset: str = "random"


@dataclasses.dataclass(frozen=True)
class CommandEvent(messages.Event):
    """UI -> sim: trigger Oracle IK, trained VLA policy, Home, or Stop."""

    mode: str = "oracle"
    instruction: str = ""


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
    """UI -> sim: write current MjSpec scene to scene.xml."""


@dataclasses.dataclass(frozen=True)
class VlaTelemetry(messages.Snapshot):
    """sim -> UI: live rollout status and target metrics."""

    seed: int = 42
    sim_time: float = 0.0
    mode: str = "idle"
    instruction: str = ""
    lighting_preset: str = "nominal"
    step_idx: int = 0
    total_steps: int = 0
    dist_to_bin_m: float = 0.0
    success: bool = False
    vla_ready: bool = False
    status_msg: str = "Ready"
