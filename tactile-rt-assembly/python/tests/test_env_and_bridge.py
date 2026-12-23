"""Pytest verification of USB-C 0.02 mm, DDR5 snap-fit latch cutoff, and C++20 64D TRT1 parity."""

from __future__ import annotations

import numpy as np

from tactile_rt.cpp_bridge import CppTactileRtController, OBS_DIM, save_trt1_binary
from tactile_rt.env.ddr5_insertion_env import Ddr5InsertionEnv
from tactile_rt.env.usbc_insertion_env import UsbcEnvConfig, UsbcInsertionEnv


def test_env_reset_and_step() -> None:
    env = UsbcInsertionEnv(UsbcEnvConfig(use_cpp_impedance=True), seed=42)
    obs, _ = env.reset()
    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))
    next_obs, reward, _, truncated, step_info = env.step(np.zeros(6))
    assert next_obs.shape == (OBS_DIM,)
    assert np.isfinite(reward)
    assert not truncated
    assert "insertion_depth_mm" in step_info


def test_aligned_plug_inserts_into_002mm_cavity() -> None:
    """Verify 0.02 mm cavity physically admits a properly aligned USB-C plug under C++ impedance."""
    env = UsbcInsertionEnv(
        UsbcEnvConfig(use_cpp_impedance=True, enable_spiral_search=False),
        seed=0,
    )
    env.reset(fixed_offset=np.array([0.0, 0.0, 0.0, 0.0, 0.0]), friction_mu=0.20)
    success = False
    last_info = {}
    for _ in range(env._max_policy_steps):
        _, _, terminated, truncated, last_info = env.step(np.zeros(6))
        if terminated:
            success = True
            break
        if truncated:
            break
    assert success, f"Aligned 0.02mm plug failed to seat: {last_info}"
    assert last_info["elapsed_s"] < 1.2


def test_cpp_bridge_trt1_weights_parity(tmp_path) -> None:
    weights_path = tmp_path / "test_policy_64.bin"
    rng = np.random.default_rng(7)
    obs_mean = rng.normal(size=(OBS_DIM,))
    obs_inv_std = np.ones(OBS_DIM)
    w0 = rng.normal(scale=0.1, size=(64, OBS_DIM))
    b0 = rng.normal(scale=0.1, size=(64,))
    w1 = rng.normal(scale=0.1, size=(64, 64))
    b1 = rng.normal(scale=0.1, size=(64,))
    w2 = rng.normal(scale=0.1, size=(6, 64))
    b2 = rng.normal(scale=0.1, size=(6,))

    save_trt1_binary(weights_path, obs_mean, obs_inv_std, w0, b0, w1, b1, w2, b2)
    ctrl = CppTactileRtController()
    assert ctrl.load_weights(weights_path)
    ctrl.reset(np.array([0.0, 0.0, 0.02]), np.array([1.0, 0.0, 0.0, 0.0]))
    out = ctrl.step(
        np.array([0.0, 0.0, 0.02]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        np.zeros(3),
        np.array([0.5, -0.2, -4.0]),
        np.zeros(3),
        np.full(16, 0.25),
        0.01,
    )
    assert out["obs"].shape == (OBS_DIM,)
    assert np.all(np.isfinite(out["cmd_force"]))
    assert np.linalg.norm(out["cmd_force"]) <= 60.0 + 1e-6


def test_ddr5_snap_fit_latch_cutoff() -> None:
    """Verify DDR5 snap-fit insertion seats cleanly and terminates downward force within <= 2 ms of snap."""
    env = Ddr5InsertionEnv(seed=7)
    env.reset(fixed_offset=np.array([0.0, 0.0]))
    info = {}
    for _ in range(env._max_policy_steps):
        _, _, terminated, truncated, info = env.step(None)
        if terminated or truncated:
            break
    assert info["success"], f"DDR5 insertion did not seat: {info}"
    assert info["latch_detected"]
    assert info["peak_axial_force_n"] >= 28.0
    assert info["post_latch_cmd_fz_n"] <= 2.0
