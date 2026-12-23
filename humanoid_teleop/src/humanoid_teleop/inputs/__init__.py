"""Human teleoperation input adapters (Synthetic, Meta Quest 3 WebXR, Webcam)."""

from humanoid_teleop.inputs.quest3_bridge import (
    Quest3WebSocketBridge,
    parse_quest3_packet,
    webxr_to_mujoco_pos,
    webxr_to_mujoco_quat,
)
from humanoid_teleop.inputs.synthetic import (
    PRESET_NAMES,
    SyntheticHumanGenerator,
)
from humanoid_teleop.inputs.webcam_tracker import (
    OneEuroFilter,
    WebcamPoseTracker,
    landmarks_to_human_pose,
)

__all__ = [
    "OneEuroFilter",
    "PRESET_NAMES",
    "Quest3WebSocketBridge",
    "SyntheticHumanGenerator",
    "WebcamPoseTracker",
    "landmarks_to_human_pose",
    "parse_quest3_packet",
    "webxr_to_mujoco_pos",
    "webxr_to_mujoco_quat",
]
