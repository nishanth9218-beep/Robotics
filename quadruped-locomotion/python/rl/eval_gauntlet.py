"""Closed-Loop 500 Hz Compiled C++ Controller Gauntlet Verification in MuJoCo."""
from __future__ import annotations

import argparse
import math
import pathlib

import mujoco
import numpy as np

from .constants import DEFAULT_JOINT_POS, SIM_DT
from .env import QuadrupedEnv, _quat_rotate_inverse
from .export_cpp import CppControllerWrapper


def run_gauntlet(
    weights_path: str = "checkpoints/locomotion_policy.rma1",
    lib_path: str = "cpp/build/liblocomotion_500hz.dylib",
    duration_sec: float = 16.0,
    policy_decimation: int = 5,
    initial_temp_c: float = 25.0,
) -> dict[str, float]:
    env = QuadrupedEnv(
        world="gauntlet",
        decimation=1,
        episode_seconds=duration_sec,
        seed=7,
        curriculum_level=1.0,
    )
    env.reset(fixed_gauntlet_start=True)

    cpp = CppControllerWrapper(lib_path, policy_decimation=policy_decimation)
    cpp.load_weights(weights_path)
    cpp.reset(initial_temp_c=initial_temp_c)

    total_ticks = int(round(duration_sec / SIM_DT))  # 500 Hz ticks
    payload_drop_tick = int(3.0 / SIM_DT)
    kick_start_tick = int(6.0 / SIM_DT)
    kick_end_tick = kick_start_tick + 60  # 120 ms heavy kick

    latencies_us: list[float] = []
    hmap_rmses_cm: list[float] = []
    payload_ests_before: list[float] = []
    payload_ests_after: list[float] = []
    fric_ests_oil: list[float] = []
    fric_ests_normal: list[float] = []
    rate_clamped_count = 0
    thermal_clamped_count = 0
    max_temp_c = initial_temp_c
    prev_tau = np.zeros(12, dtype=np.float32)
    max_x = 0.0
    fallen = False
    fell_at_sec = -1.0

    for tick in range(total_ticks):
        t_sec = tick * SIM_DT

        # Scenario event 1: Drop 5.0 kg payload onto robot's back at t = 3.0 s
        if tick == payload_drop_tick:
            env.payload_kg = 5.0
            env._apply_payload(5.0)
            print(f"[t={t_sec:5.2f}s] EVENT: Dropped 5.0 kg payload onto robot back (x={env.data.qpos[0]:.2f}m)")

        # Scenario event 2: Heavy 120 N lateral kick at t = 6.0 s
        if tick == kick_start_tick:
            print(f"[t={t_sec:5.2f}s] EVENT: Heavy 120 N lateral kick impact (x={env.data.qpos[0]:.2f}m)")
        if kick_start_tick <= tick < kick_end_tick:
            env.data.xfrc_applied[env.trunk_id, :3] = [15.0, 120.0, -10.0]
        else:
            env.data.xfrc_applied[env.trunk_id, :3] = [0.0, 0.0, 0.0]

        quat = env.data.qpos[3:7]
        w, x, y, z = quat
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        ang_vel = _quat_rotate_inverse(quat, env.data.qvel[3:6]).astype(np.float32)
        proj_grav = _quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])).astype(np.float32)
        accel = env.data.sensor("imu_accel").data.astype(np.float32)
        q = env.data.qpos[7:].astype(np.float32)
        dq = env.data.qvel[6:].astype(np.float32)

        # Gentle heading-hold yaw command so robot walks straight through the gauntlet corridor
        yaw_err = -yaw
        wz_cmd = float(np.clip(1.2 * yaw_err, -0.5, 0.5))
        vel_cmd = np.array([0.85, 0.0, wz_cmd], dtype=np.float32)

        cmd = cpp.step(ang_vel, proj_grav, accel, q, dq, prev_tau, vel_cmd)
        tau_cmd = np.ctypeslib.as_array(cmd.tau_cmd).copy()
        prev_tau = tau_cmd

        env.data.ctrl[:] = tau_cmd
        mujoco.mj_step(env.model, env.data)

        latencies_us.append(cmd.inference_time_us)
        max_temp_c = max(max_temp_c, float(cmd.max_winding_temp_c))
        rate_clamped_count += sum(int(cmd.rate_clamped[i]) for i in range(12))
        thermal_clamped_count += sum(int(cmd.thermal_clamped[i]) for i in range(12))
        max_x = max(max_x, float(env.data.qpos[0]))

        # Ground truth telemetry comparison (sampled every 10 ticks = 50 Hz)
        if tick % 10 == 0:
            gt_hmap, gz, pt_fric, _, _ = env.terrain.query_grid_and_point(
                float(env.data.qpos[0]), float(env.data.qpos[1]), yaw
            )
            pred_hmap = np.ctypeslib.as_array(cmd.height_map)
            rmse_cm = float(100.0 * np.sqrt(np.mean((pred_hmap - gt_hmap) ** 2)))
            hmap_rmses_cm.append(rmse_cm)

            if 0.5 < t_sec < 2.9:
                payload_ests_before.append(float(cmd.payload_kg_est))
            if 3.2 < t_sec < 5.8:
                payload_ests_after.append(float(cmd.payload_kg_est))
            if pt_fric < 0.2:
                fric_ests_oil.append(float(cmd.friction_est))
            else:
                fric_ests_normal.append(float(cmd.friction_est))

            if proj_grav[2] > -0.35 or (float(env.data.qpos[2]) - gz) < 0.13:
                fallen = True
                fell_at_sec = t_sec
                print(f"[t={t_sec:5.2f}s] Robot fell at x={env.data.qpos[0]:.2f}m")
                break

    cpp.close()

    summary = {
        "final_x_m": float(env.data.qpos[0]),
        "max_x_m": max_x,
        "survived": 0.0 if fallen else 1.0,
        "fell_at_sec": fell_at_sec,
        "mean_cpp_us": float(np.mean(latencies_us)),
        "p99_cpp_us": float(np.percentile(latencies_us, 99)),
        "blind_hmap_rmse_cm": float(np.mean(hmap_rmses_cm)) if hmap_rmses_cm else 0.0,
        "rma_payload_before_kg": float(np.mean(payload_ests_before)) if payload_ests_before else 0.0,
        "rma_payload_after_kg": float(np.mean(payload_ests_after)) if payload_ests_after else 0.0,
        "rma_fric_normal": float(np.mean(fric_ests_normal)) if fric_ests_normal else 0.0,
        "rma_fric_oil": float(np.mean(fric_ests_oil)) if fric_ests_oil else 0.0,
        "max_winding_temp_c": max_temp_c,
        "rate_clamped_events": float(rate_clamped_count),
        "thermal_clamped_events": float(thermal_clamped_count),
    }

    print("\n=== Closed-Loop 500 Hz C++ Gauntlet Summary ===")
    for k, v in summary.items():
        print(f"  {k:26s}: {v:.3f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="checkpoints/locomotion_policy.rma1")
    parser.add_argument("--lib", type=str, default="cpp/build/liblocomotion_500hz.dylib")
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--decimation", type=int, default=5)
    parser.add_argument("--init-temp", type=float, default=25.0)
    args = parser.parse_args()
    run_gauntlet(
        weights_path=args.weights,
        lib_path=args.lib,
        duration_sec=args.duration,
        policy_decimation=args.decimation,
        initial_temp_c=args.init_temp,
    )
