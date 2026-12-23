"""Integration tests for Python RL models, RMA1 weight export, and C++ 500 Hz closed-loop."""
from __future__ import annotations

import pathlib

import numpy as np
import torch

from python.rl.constants import HEIGHT_MAP_DIM, HISTORY_LEN, HIST_FEAT_DIM, KIN_FEAT_DIM, NUM_JOINTS
from python.rl.env import QuadrupedEnv
from python.rl.export_cpp import CppControllerWrapper, export_rma1_weights, verify_cpp_parity
from python.rl.models import ActorMLP, BlindTerrainEstimator, RMAHistoryEncoder

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIB_PATH = ROOT / "cpp" / "build" / "liblocomotion_500hz.dylib"


def test_rma1_export_and_cpp_parity(tmp_path: pathlib.Path) -> None:
    rma = RMAHistoryEncoder()
    terrain = BlindTerrainEstimator()
    actor = ActorMLP()
    weights_file = tmp_path / "parity.rma1"
    export_rma1_weights(weights_file, rma, terrain, actor)

    diff = verify_cpp_parity(weights_file, LIB_PATH, rma, terrain, actor)
    assert diff < 1e-4, f"PyTorch vs C++ mismatch: {diff}"


def test_closed_loop_mujoco_with_cpp(tmp_path: pathlib.Path) -> None:
    rma = RMAHistoryEncoder()
    terrain = BlindTerrainEstimator()
    actor = ActorMLP()
    weights_file = tmp_path / "loop.rma1"
    export_rma1_weights(weights_file, rma, terrain, actor)

    env = QuadrupedEnv(world="gauntlet", decimation=1, episode_seconds=1.0, seed=1)
    env.reset(fixed_gauntlet_start=True)

    cpp = CppControllerWrapper(LIB_PATH, policy_decimation=5)
    cpp.load_weights(weights_file)
    cpp.reset(initial_temp_c=30.0)

    prev_tau = np.zeros(NUM_JOINTS, dtype=np.float32)
    for _ in range(100):
        cmd = cpp.step(
            np.zeros(3, dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
            np.array([0.0, 0.0, 9.81], dtype=np.float32),
            env.data.qpos[7:].astype(np.float32),
            env.data.qvel[6:].astype(np.float32),
            prev_tau,
            np.array([0.5, 0.0, 0.0], dtype=np.float32),
        )
        tau = np.ctypeslib.as_array(cmd.tau_cmd).copy()
        assert np.all(np.isfinite(tau))
        assert cmd.inference_time_us < 2000.0
        prev_tau = tau

    cpp.close()


def test_model_shapes() -> None:
    rma = RMAHistoryEncoder()
    terrain = BlindTerrainEstimator()
    actor = ActorMLP()
    hist = torch.zeros(4, HIST_FEAT_DIM, HISTORY_LEN)
    kin = torch.zeros(4, KIN_FEAT_DIM)
    base = torch.zeros(4, 45)

    z, aux = rma(hist)
    hmap, tlat = terrain(hist, kin)
    act = actor(base, z, tlat)
    assert z.shape == (4, 8)
    assert aux.shape == (4, 4)
    assert hmap.shape == (4, HEIGHT_MAP_DIM)
    assert tlat.shape == (4, 16)
    assert act.shape == (4, NUM_JOINTS)
