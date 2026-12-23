"""System 2 Vision-Language Task Planner & Closed-Loop Failure Recovery Critic.

Provides:
1. System2TaskPlanner: 2 Hz VLM-style sub-goal decomposer that parses complex
   multi-step natural language commands ("sort all irregular objects...",
   "...then...") and grounds remaining pick-zone objects in the live 3D point cloud.
2. GraspRecoveryCritic: monitors gripper finger aperture and post-lift Z/wrist-ROI
   feedback; aborts empty/slipped grasps, opens jaws, retreats to hover, and
   re-triggers pick_xyz grounding (up to max_retries).
3. System2VLAController: unified hierarchical System-2 (2 Hz) + System-1 (30 Hz)
   closed-loop controller for MuJoCo evaluation, Studio, and ROS 2 deployment.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .env import Observation, rotmat_to_rot6d
from .kinematics import make_topdown_pose
from .pointcloud import PICK_ZONE_MAX, PICK_ZONE_MIN


COLOR_KEYS = ("red", "green", "blue")
BIN_ALIASES: Dict[str, str] = {
    "left": "red bin",
    "center": "green bin",
    "middle": "green bin",
    "right": "blue bin",
    "red": "red bin",
    "green": "green bin",
    "blue": "blue bin",
}


@dataclasses.dataclass
class SubGoal:
    """Single atomic pick-and-place instruction for System 1 PointCloudVLA."""

    target_color: str
    target_bin_phrase: str
    instruction: str
    completed: bool = False
    attempts: int = 0


def detect_pick_zone_colors(pointcloud: np.ndarray) -> Dict[str, np.ndarray]:
    """Detect remaining colored object centroids in the tabletop pick zone from 3D PCD."""
    if len(pointcloud) == 0:
        return {}
    xyz = pointcloud[:, :3]
    rgb = pointcloud[:, 3:6]

    # Filter strictly above table surface inside pick zone
    in_pick = (
        (xyz[:, 0] >= PICK_ZONE_MIN[0])
        & (xyz[:, 0] <= PICK_ZONE_MAX[0])
        & (xyz[:, 1] >= PICK_ZONE_MIN[1])
        & (xyz[:, 1] <= PICK_ZONE_MAX[1])
        & (xyz[:, 2] >= 0.008)
        & (xyz[:, 2] <= 0.065)
    )
    pts_xyz = xyz[in_pick]
    pts_rgb = rgb[in_pick]
    if len(pts_xyz) == 0:
        return {}

    rgb_sum = np.maximum(pts_rgb.sum(axis=1, keepdims=True), 1e-4)
    chroma = pts_rgb / rgb_sum  # Illumination-invariant color channels

    detected: Dict[str, np.ndarray] = {}
    masks = {
        "red": (chroma[:, 0] > 0.45) & (chroma[:, 0] > chroma[:, 1] * 1.4) & (chroma[:, 0] > chroma[:, 2] * 1.4),
        "green": (chroma[:, 1] > 0.42) & (chroma[:, 1] > chroma[:, 0] * 1.3) & (chroma[:, 1] > chroma[:, 2] * 1.3),
        "blue": (chroma[:, 2] > 0.43) & (chroma[:, 2] > chroma[:, 0] * 1.35) & (chroma[:, 2] > chroma[:, 1] * 1.15),
    }
    for cname, mask in masks.items():
        if int(np.sum(mask)) >= 3:
            detected[cname] = pts_xyz[mask].mean(axis=0).astype(np.float32)
    return detected


class System2TaskPlanner:
    """2 Hz Vision-Language Task Planner decomposing multi-step commands."""

    def __init__(self, plan_interval_steps: int = 10) -> None:
        self.plan_interval_steps = plan_interval_steps
        self.subgoals: List[SubGoal] = []
        self.active_idx: int = 0
        self.raw_command: str = ""

    def decompose(self, command: str, obs: Observation) -> List[SubGoal]:
        """Parse multi-step natural language command grounded in current 3D point cloud."""
        self.raw_command = command.strip()
        self.active_idx = 0
        text = self.raw_command.lower()
        detected = detect_pick_zone_colors(obs.pointcloud)
        avail_colors = list(detected.keys()) if detected else list(COLOR_KEYS)

        # Case 1: Universal / multi-object sorting command ("sort all ...", "clear the table")
        if any(kw in text for kw in ("all ", "every ", "clear the table", "sort everything")):
            forced_bin: Optional[str] = None
            for alias, bin_name in BIN_ALIASES.items():
                if re.search(rf"\b(?:into|in|to)\s+(?:the\s+)?{alias}\b", text):
                    forced_bin = bin_name
                    break

            # Filter colors if user specified a subset (e.g. "all red and blue items")
            mentioned_colors = [c for c in COLOR_KEYS if re.search(rf"\b{c}\b", text) and f"{c} bin" not in text and f"{c} tray" not in text]
            target_colors = [c for c in avail_colors if c in mentioned_colors] if mentioned_colors else avail_colors

            goals = []
            for c in target_colors:
                b_phrase = forced_bin if forced_bin is not None else f"{c} bin"
                goals.append(
                    SubGoal(
                        target_color=c,
                        target_bin_phrase=b_phrase,
                        instruction=f"pick up the {c} irregular item and place it in the {b_phrase}",
                    )
                )
            self.subgoals = goals
            return goals

        # Case 2: Sequential multi-clause instructions ("... then ...", "..., ...")
        clauses = [
            cl.strip()
            for cl in re.split(r"\b(?:and\s+then|then)\b|;|,(?=\s*(?:pick|grab|take|lift|move|sort|put|place))", text)
            if cl.strip()
        ]
        goals = []
        for cl in clauses:
            found_color = next((c for c in COLOR_KEYS if re.search(rf"\b{c}\b", cl)), None)
            if found_color is None and avail_colors:
                found_color = avail_colors[len(goals) % len(avail_colors)]
            found_color = found_color or "red"

            bin_match = None
            for alias, bin_name in BIN_ALIASES.items():
                if re.search(rf"\b(?:into|in|to)\s+(?:the\s+)?{alias}\b", cl):
                    bin_match = bin_name
                    break
            b_phrase = bin_match if bin_match is not None else f"{found_color} bin"
            instr = cl if len(clauses) == 1 else f"pick up the {found_color} irregular item and place it in the {b_phrase}"
            goals.append(SubGoal(target_color=found_color, target_bin_phrase=b_phrase, instruction=instr))

        if not goals:
            goals = [SubGoal(target_color="red", target_bin_phrase="red bin", instruction=self.raw_command)]
        self.subgoals = goals
        return goals

    @property
    def current_goal(self) -> Optional[SubGoal]:
        if 0 <= self.active_idx < len(self.subgoals):
            return self.subgoals[self.active_idx]
        return None

    def advance_goal(self) -> Optional[SubGoal]:
        if self.active_idx < len(self.subgoals):
            self.subgoals[self.active_idx].completed = True
            self.active_idx += 1
        return self.current_goal


class GraspRecoveryCritic:
    """Monitors gripper aperture, descent progress & post-lift height for retries."""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries
        self.retries_used: int = 0
        self.close_command_steps: int = 0
        self.descent_stall_steps: int = 0
        self.recovery_queue: List[np.ndarray] = []
        self.in_recovery: bool = False
        self.slip_events: int = 0

    def reset(self) -> None:
        self.retries_used = 0
        self.close_command_steps = 0
        self.descent_stall_steps = 0
        self.recovery_queue.clear()
        self.in_recovery = False
        self.slip_events = 0

    def _build_retreat_waypoints(self, obs: Observation) -> List[np.ndarray]:
        """Generate vertical open-jaw retreat back to hover above pick zone."""
        ee_pos = obs.proprio[6:9]
        hover_x = float(np.clip(ee_pos[0], 0.18, 0.36))
        hover_y = float(np.clip(ee_pos[1], -0.18, 0.18))
        p_open_low, r_top = make_topdown_pose(hover_x, hover_y, max(float(ee_pos[2]), 0.05), 0.0)
        p_hover, _ = make_topdown_pose(0.17, 0.0, 0.28, 0.0)

        wpts = [np.concatenate([p_open_low, rotmat_to_rot6d(r_top), [1.0]]).astype(np.float32)] * 2
        for i in range(1, 6):
            a = i / 5.0
            p = (1.0 - a) * p_open_low + a * p_hover
            wpts.append(np.concatenate([p, rotmat_to_rot6d(r_top), [1.0]]).astype(np.float32))
        return wpts

    def check_and_step(
        self,
        obs: Observation,
        predicted_action: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """Inspect observation + action; return (action_to_execute, reset_policy_flag)."""
        if self.recovery_queue:
            act = self.recovery_queue.pop(0)
            if not self.recovery_queue:
                self.in_recovery = False
                return act, True  # Signal policy runner to re-trigger pick_xyz grounding
            return act, False

        ee_z = float(obs.proprio[8])
        grip_actual = float(obs.proprio[15])
        pred_grip = float(predicted_action[9])

        if pred_grip < 0.25:
            self.close_command_steps += 1
        else:
            self.close_command_steps = 0

        if 0.032 < ee_z < 0.085 and pred_grip > 0.35:
            self.descent_stall_steps += 1
        else:
            self.descent_stall_steps = 0

        # Failure detection:
        # 1) After >= 5 steps of closing command, physical fingers pinched shut (< 0.08 norm = empty air)
        # 2) Lifting/transiting above z > 0.065m with empty pinched fingers
        # 3) Stalled during pre-grasp descent above table for >= 10 steps
        empty_pinch = self.close_command_steps >= 5 and grip_actual < 0.08
        lifted_empty = ee_z > 0.065 and pred_grip < 0.25 and grip_actual < 0.09
        stalled_descent = self.descent_stall_steps >= 10

        if (empty_pinch or lifted_empty or stalled_descent) and self.retries_used < self.max_retries:
            self.retries_used += 1
            self.slip_events += 1
            self.close_command_steps = 0
            self.descent_stall_steps = 0
            self.in_recovery = True
            self.recovery_queue = self._build_retreat_waypoints(obs)
            act = self.recovery_queue.pop(0)
            return act, False

        return predicted_action, False


class System2VLAController:
    """Hierarchical System-2 (2 Hz VLM Planner + Critic) + System-1 (PointCloudVLA)."""

    def __init__(
        self,
        policy_runner,
        max_steps_per_goal: int = 85,
        max_retries_per_goal: int = 2,
    ) -> None:
        self.policy = policy_runner
        self.planner = System2TaskPlanner()
        self.critic = GraspRecoveryCritic(max_retries=max_retries_per_goal)
        self.max_steps_per_goal = max_steps_per_goal
        self.goal_step: int = 0
        self._home_transition: List[np.ndarray] = []

    def reset(self, command: str, obs: Observation) -> List[SubGoal]:
        self.policy.reset()
        self.critic.reset()
        self.goal_step = 0
        self._home_transition.clear()
        return self.planner.decompose(command, obs)

    def _queue_return_home(self, obs: Observation) -> None:
        ee_pos = obs.proprio[6:9]
        p_lift, r_top = make_topdown_pose(float(ee_pos[0]), float(ee_pos[1]), 0.24, 0.0)
        p_home, _ = make_topdown_pose(0.16, 0.0, 0.30, 0.0)
        self._home_transition = [np.concatenate([p_lift, rotmat_to_rot6d(r_top), [1.0]]).astype(np.float32)]
        for i in range(1, 6):
            a = i / 5.0
            p = (1.0 - a) * p_lift + a * p_home
            self._home_transition.append(np.concatenate([p, rotmat_to_rot6d(r_top), [1.0]]).astype(np.float32))

    def step(self, obs: Observation) -> Tuple[np.ndarray, Optional[SubGoal], bool]:
        """Compute next 10D action for current sub-goal; returns (action, active_goal, all_done)."""
        if self._home_transition:
            act = self._home_transition.pop(0)
            return act, self.planner.current_goal, False

        goal = self.planner.current_goal
        if goal is None:
            ee_pos = obs.proprio[6:9]
            p, r = make_topdown_pose(float(ee_pos[0]), float(ee_pos[1]), 0.18, 0.0)
            return np.concatenate([p, rotmat_to_rot6d(r), [1.0]]).astype(np.float32), None, True

        # Check if current sub-goal finished (timeout or target item cleared pick zone & released)
        goal_cleared = (
            self.goal_step >= 48
            and float(obs.proprio[15]) > 0.7
            and goal.target_color not in detect_pick_zone_colors(obs.pointcloud)
        )
        if self.goal_step >= self.max_steps_per_goal or goal_cleared:
            goal = self.planner.advance_goal()
            self.policy.reset()
            self.critic.reset()
            self.goal_step = 0
            if goal is None:
                ee_pos = obs.proprio[6:9]
                p, r = make_topdown_pose(float(ee_pos[0]), float(ee_pos[1]), 0.18, 0.0)
                return np.concatenate([p, rotmat_to_rot6d(r), [1.0]]).astype(np.float32), None, True
            self._queue_return_home(obs)
            return self._home_transition.pop(0), goal, False

        # Feed current sub-goal instruction to System-1 PointCloudVLA
        sub_obs = Observation(
            overhead_rgb=obs.overhead_rgb,
            wrist_rgb=obs.wrist_rgb,
            pointcloud=obs.pointcloud,
            proprio=obs.proprio,
            instruction=goal.instruction,
        )
        raw_act = self.policy.act(sub_obs)
        act, should_reset_policy = self.critic.check_and_step(sub_obs, raw_act)
        if should_reset_policy:
            self.policy.reset()
            self.goal_step = max(0, self.goal_step - 20)  # Grant extra budget for retry
        else:
            self.goal_step += 1

        return act, goal, False
