"""Phase 2: DAgger Distillation of RMA 50ms Online Encoder & Blind Terrain Estimator."""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import HEIGHT_MAP_DIM, HISTORY_LEN, HIST_FEAT_DIM, KIN_FEAT_DIM, PRIV_ENV_DIM, RMA_AUX_DIM
from .export_cpp import export_rma1_weights, verify_cpp_parity
from .models import AsymmetricTeacherCritic, RMAHistoryEncoder
from .vec_env import SubprocVecEnv


def train_phase2(
    phase1_ckpt: str = "checkpoints/phase1_teacher.pt",
    num_envs: int = 8,
    num_iters: int = 60,
    steps_per_env: int = 128,
    out_ckpt: str = "checkpoints/phase2_student.pt",
    out_rma1: str = "checkpoints/locomotion_policy.rma1",
    lib_path: str = "cpp/build/liblocomotion_500hz.dylib",
) -> pathlib.Path:
    torch.set_num_threads(4)
    ckpt = torch.load(phase1_ckpt, map_location="cpu", weights_only=True)

    teacher = AsymmetricTeacherCritic()
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.priv_encoder.parameters():
        p.requires_grad_(False)
    for p in teacher.terrain_estimator.fc_proj.parameters():
        p.requires_grad_(False)

    rma_student = RMAHistoryEncoder()
    # Train RMA student + BlindTerrainEstimator (conv1, conv2, fc1, fc2, fc_hmap) + mild actor adaptation
    terrain_params = [
        p
        for n, p in teacher.terrain_estimator.named_parameters()
        if not n.startswith("fc_proj.")
    ]
    optimizer = torch.optim.Adam(
        [
            {"params": rma_student.parameters(), "lr": 1e-3},
            {"params": terrain_params, "lr": 1e-3},
            {"params": teacher.actor.parameters(), "lr": 1e-4},
        ]
    )

    vec_env = SubprocVecEnv(
        num_envs=num_envs,
        world="mixed",
        decimation=5,
        episode_seconds=10.0,
        seed=1024,
        curriculum_level=1.0,
    )
    obs = vec_env.reset()

    # Ring buffer of online DAgger dataset
    cap = num_envs * steps_per_env * 4
    ds_hist = torch.zeros((cap, HIST_FEAT_DIM, HISTORY_LEN), dtype=torch.float32)
    ds_kin = torch.zeros((cap, KIN_FEAT_DIM), dtype=torch.float32)
    ds_base = torch.zeros((cap, 45), dtype=torch.float32)
    ds_priv = torch.zeros((cap, PRIV_ENV_DIM), dtype=torch.float32)
    ds_hmap = torch.zeros((cap, HEIGHT_MAP_DIM), dtype=torch.float32)
    ds_aux = torch.zeros((cap, RMA_AUX_DIM), dtype=torch.float32)
    ds_ptr = 0
    ds_len = 0

    t0 = time.perf_counter()
    for it in range(1, num_iters + 1):
        rma_student.eval()
        teacher.eval()
        # Progressive DAgger mixing: transition from teacher latents to student latents
        student_prob = min(1.0, 0.25 + 0.75 * (it / max(1, num_iters // 2)))

        with torch.no_grad():
            for _ in range(steps_per_env):
                b_obs = torch.from_numpy(obs["base_obs"])
                p_env = torch.from_numpy(obs["priv_env"])
                g_map = torch.from_numpy(obs["gt_hmap"])
                h_win = torch.from_numpy(obs["hist_window"])
                k_fea = torch.from_numpy(obs["kin_feat"])
                r_aux = torch.from_numpy(obs["rma_aux"])

                if np.random.random() < student_prob:
                    z_use, _ = rma_student(h_win)
                    _, t_use = teacher.terrain_estimator(h_win, k_fea)
                else:
                    z_use = teacher.priv_encoder(p_env)
                    t_use = teacher.terrain_estimator.encode_ground_truth_hmap(g_map)

                act = teacher.actor(b_obs, z_use, t_use)
                next_obs, _, _, _ = vec_env.step(act.numpy())

                n = num_envs
                if ds_ptr + n > cap:
                    ds_ptr = 0
                ds_hist[ds_ptr : ds_ptr + n] = h_win
                ds_kin[ds_ptr : ds_ptr + n] = k_fea
                ds_base[ds_ptr : ds_ptr + n] = b_obs
                ds_priv[ds_ptr : ds_ptr + n] = p_env
                ds_hmap[ds_ptr : ds_ptr + n] = g_map
                ds_aux[ds_ptr : ds_ptr + n] = r_aux
                ds_ptr = (ds_ptr + n) % cap
                ds_len = min(cap, ds_len + n)
                obs = next_obs

        # Supervised + behavioral cloning distillation updates
        rma_student.train()
        teacher.terrain_estimator.train()
        teacher.actor.train()

        batch_size = 512
        loss_z_acc = 0.0
        loss_aux_acc = 0.0
        loss_hmap_acc = 0.0
        loss_act_acc = 0.0
        n_updates = 24

        for _ in range(n_updates):
            idx = torch.randint(0, ds_len, (batch_size,))
            h_b = ds_hist[idx]
            k_b = ds_kin[idx]
            b_b = ds_base[idx]
            p_b = ds_priv[idx]
            g_b = ds_hmap[idx]
            a_b = ds_aux[idx]

            with torch.no_grad():
                z_teacher = teacher.priv_encoder(p_b)
                tlat_teacher = teacher.terrain_estimator.encode_ground_truth_hmap(g_b)
                act_teacher = teacher.actor(b_b, z_teacher, tlat_teacher)

            z_hat, aux_hat = rma_student(h_b)
            hmap_hat, tlat_hat = teacher.terrain_estimator(h_b, k_b)
            act_student = teacher.actor(b_b, z_hat, tlat_hat)

            loss_z = F.mse_loss(z_hat, z_teacher)
            loss_aux = F.smooth_l1_loss(aux_hat, a_b)
            loss_hmap = F.mse_loss(hmap_hat, g_b) + 0.25 * F.mse_loss(tlat_hat, tlat_teacher)
            loss_act = F.mse_loss(act_student, act_teacher)

            loss = loss_z + 0.35 * loss_aux + 2.0 * loss_hmap + 0.5 * loss_act
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rma_student.parameters(), 1.0)
            nn.utils.clip_grad_norm_(terrain_params, 1.0)
            optimizer.step()

            loss_z_acc += float(loss_z.item())
            loss_aux_acc += float(loss_aux.item())
            loss_hmap_acc += float(loss_hmap.item())
            loss_act_acc += float(loss_act.item())

        if it % 10 == 0 or it == 1 or it == num_iters:
            hmap_rmse_cm = 100.0 * np.sqrt(loss_hmap_acc / n_updates)
            print(
                f"[Phase2 It {it:2d}/{num_iters}] p_stu={student_prob:.2f} "
                f"L_z={loss_z_acc/n_updates:.4f} L_aux={loss_aux_acc/n_updates:.4f} "
                f"hmap_RMSE={hmap_rmse_cm:.2f}cm L_act={loss_act_acc/n_updates:.4f} "
                f"t={time.perf_counter()-t0:.1f}s"
            )

    vec_env.close()

    ckpt_out = pathlib.Path(out_ckpt)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "rma": rma_student.state_dict(),
            "terrain": teacher.terrain_estimator.state_dict(),
            "actor": teacher.actor.state_dict(),
        },
        ckpt_out,
    )

    rma1_path = pathlib.Path(out_rma1)
    export_rma1_weights(rma1_path, rma_student, teacher.terrain_estimator, teacher.actor)
    if pathlib.Path(lib_path).exists():
        diff = verify_cpp_parity(
            rma1_path, lib_path, rma_student, teacher.terrain_estimator, teacher.actor
        )
        print(f"Exported {rma1_path} | PyTorch <-> C++ parity max_abs_diff = {diff:.2e}")
        assert diff < 1e-4, f"Parity check failed: {diff}"

    return rma1_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1", type=str, default="checkpoints/phase1_teacher.pt")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-iters", type=int, default=60)
    parser.add_argument("--steps-per-env", type=int, default=128)
    parser.add_argument("--out-rma1", type=str, default="checkpoints/locomotion_policy.rma1")
    args = parser.parse_args()
    train_phase2(
        phase1_ckpt=args.phase1,
        num_envs=args.num_envs,
        num_iters=args.num_iters,
        steps_per_env=args.steps_per_env,
        out_rma1=args.out_rma1,
    )
