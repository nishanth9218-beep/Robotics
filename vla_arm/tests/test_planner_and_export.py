"""Unit tests for System 2 Task Planner, Grasp Recovery Critic, ONNX export, and ROS 2 files."""

import pathlib

import numpy as np

from vla_arm.env import Observation
from vla_arm.planner import (
    GraspRecoveryCritic,
    System2TaskPlanner,
    detect_pick_zone_colors,
)


def _make_synthetic_obs(ee_z: float = 0.25, grip: float = 1.0) -> Observation:
    rng = np.random.default_rng(7)
    # 3 colored point clusters in tabletop pick zone
    red_pts = np.column_stack([
        rng.normal(0.26, 0.008, 25),
        rng.normal(0.10, 0.008, 25),
        rng.uniform(0.012, 0.035, 25),
        np.full(25, 0.85),
        np.full(25, 0.15),
        np.full(25, 0.15),
    ])
    blue_pts = np.column_stack([
        rng.normal(0.32, 0.008, 25),
        rng.normal(-0.10, 0.008, 25),
        rng.uniform(0.012, 0.035, 25),
        np.full(25, 0.15),
        np.full(25, 0.35),
        np.full(25, 0.85),
    ])
    pcd = np.vstack([red_pts, blue_pts]).astype(np.float32)
    prop = np.zeros(16, dtype=np.float32)
    prop[6:9] = [0.26, 0.10, ee_z]
    prop[15] = grip
    return Observation(
        overhead_rgb=np.zeros((96, 128, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((96, 128, 3), dtype=np.uint8),
        pointcloud=pcd,
        proprio=prop,
        instruction="sort all irregular objects into the left bin",
    )


def test_system2_planner_decomposes_universal_and_sequential():
    obs = _make_synthetic_obs()
    detected = detect_pick_zone_colors(obs.pointcloud)
    assert set(detected.keys()) == {"red", "blue"}

    planner = System2TaskPlanner()
    goals_all = planner.decompose("sort all irregular objects into the left bin", obs)
    assert len(goals_all) == 2
    assert all("red bin" in g.target_bin_phrase for g in goals_all)

    goals_seq = planner.decompose(
        "pick up the red l-bracket and place it in the red bin, then sort the blue part into the right bin",
        obs,
    )
    assert len(goals_seq) == 2
    assert goals_seq[0].target_color == "red" and goals_seq[0].target_bin_phrase == "red bin"
    assert goals_seq[1].target_color == "blue" and goals_seq[1].target_bin_phrase == "blue bin"


def test_grasp_recovery_critic_triggers_on_empty_pinch():
    critic = GraspRecoveryCritic(max_retries=2)
    # Simulate arm lifting above z=0.075m with pinched empty jaws (grip=0.01 < 0.045)
    obs_slip = _make_synthetic_obs(ee_z=0.085, grip=0.01)
    pred_act = np.array([0.47, 0.0, 0.15, -1, 0, 0, 0, 1, 0, 0.0], dtype=np.float32)

    out_act, reset_flag = critic.check_and_step(obs_slip, pred_act)
    assert critic.in_recovery is True
    assert critic.slip_events == 1
    assert out_act[9] == 1.0  # Opens jaws immediately to recover
    assert reset_flag is False

    # Drain retreat waypoints until recovery finishes -> signals policy reset
    got_reset = False
    for _ in range(10):
        _, got_reset = critic.check_and_step(obs_slip, pred_act)
        if got_reset:
            break
    assert got_reset is True
    assert critic.in_recovery is False


def test_ros2_bridge_files_present():
    root = pathlib.Path(__file__).resolve().parents[1]
    assert (root / "ros2_ws" / "src" / "vla_arm_control" / "src" / "vla_cartesian_bridge.cpp").exists()
    assert (root / "ros2_ws" / "src" / "vla_arm_control" / "CMakeLists.txt").exists()
    assert (root / "ros2_ws" / "src" / "vla_arm_control" / "config" / "ros2_controllers.yaml").exists()
    assert (root / "docker" / "Dockerfile.vla_ros2").exists()
    assert (root / "deploy" / "build_trt.sh").exists()
