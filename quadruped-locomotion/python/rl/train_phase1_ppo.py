"""Phase 1: Train Privileged Teacher Policy via Asymmetric PPO across DR & Gauntlet."""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

from .constants import HEIGHT_MAP_DIM, NUM_JOINTS, PRIV_ENV_DIM
from .models import AsymmetricTeacherCritic
from .vec_env import SubprocVecEnv


def train_phase1(
    num_envs: int = 8,
    num_iters: int = 120,
    steps_per_env: int = 128,
    lr: float = 4e-4,
    out_ckpt: str = "checkpoints/phase1_teacher.pt",
) -> pathlib.Path:
    device = torch.device("cpu")
    torch.set_num_threads(4)

    vec_env = SubprocVecEnv(
        num_envs=num_envs,
        world="mixed",
        decimation=5,
        episode_seconds=10.0,
        seed=42,
        curriculum_level=0.05,
        include_history=False,
    )

    model = AsymmetricTeacherCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    obs = vec_env.reset()
    ep_rewards = np.zeros(num_envs, dtype=np.float32)
    completed_rewards: list[float] = []
    completed_falls = 0
    completed_eps = 0

    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    best_mean_rew = -1e9
    ckpt_path = pathlib.Path(out_ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    for it in range(1, num_iters + 1):
        # Progressive curriculum from 0.05 -> 1.0 over first 65% of training
        curr = min(1.0, 0.05 + 0.95 * (it / max(1, int(0.65 * num_iters))))
        vec_env.set_curriculum(curr)

        buf_base = torch.zeros((steps_per_env, num_envs, 45), dtype=torch.float32)
        buf_priv = torch.zeros((steps_per_env, num_envs, PRIV_ENV_DIM), dtype=torch.float32)
        buf_hmap = torch.zeros((steps_per_env, num_envs, HEIGHT_MAP_DIM), dtype=torch.float32)
        buf_lvel = torch.zeros((steps_per_env, num_envs, 3), dtype=torch.float32)
        buf_act = torch.zeros((steps_per_env, num_envs, NUM_JOINTS), dtype=torch.float32)
        buf_logp = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
        buf_rew = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
        buf_done = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
        buf_val = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)

        with torch.no_grad():
            for t in range(steps_per_env):
                b_obs = torch.from_numpy(obs["base_obs"])
                p_env = torch.from_numpy(obs["priv_env"])
                g_map = torch.from_numpy(obs["gt_hmap"])
                l_vel = torch.from_numpy(obs["base_lin_vel"])

                act, logp = model.act(b_obs, p_env, g_map)
                val = model.evaluate_critic(b_obs, p_env, g_map, l_vel)

                next_obs, rew, done, infos = vec_env.step(act.numpy())

                buf_base[t] = b_obs
                buf_priv[t] = p_env
                buf_hmap[t] = g_map
                buf_lvel[t] = l_vel
                buf_act[t] = act
                buf_logp[t] = logp
                buf_rew[t] = torch.from_numpy(rew)
                buf_done[t] = torch.from_numpy(done.astype(np.float32))
                buf_val[t] = val

                ep_rewards += rew
                for e_idx, d_flag in enumerate(done):
                    if d_flag:
                        completed_rewards.append(float(ep_rewards[e_idx]))
                        ep_rewards[e_idx] = 0.0
                        completed_eps += 1
                        if infos[e_idx].get("fallen", False):
                            completed_falls += 1
                obs = next_obs

            last_val = model.evaluate_critic(
                torch.from_numpy(obs["base_obs"]),
                torch.from_numpy(obs["priv_env"]),
                torch.from_numpy(obs["gt_hmap"]),
                torch.from_numpy(obs["base_lin_vel"]),
            )

        # Compute GAE advantages
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(num_envs, dtype=torch.float32)
        for t in reversed(range(steps_per_env)):
            next_nonterm = 1.0 - buf_done[t]
            next_vals = last_val if t == steps_per_env - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_vals * next_nonterm - buf_val[t]
            last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten batch
        B = steps_per_env * num_envs
        f_base = buf_base.reshape(B, -1)
        f_priv = buf_priv.reshape(B, -1)
        f_hmap = buf_hmap.reshape(B, -1)
        f_lvel = buf_lvel.reshape(B, -1)
        f_act = buf_act.reshape(B, -1)
        f_logp = buf_logp.reshape(B)
        f_adv = adv.reshape(B)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(B)

        # Cosine LR decay
        frac = 1.0 - (it - 1) / max(1, num_iters)
        optimizer.param_groups[0]["lr"] = max(8e-5, lr * frac)

        mb_size = B // 4
        for _epoch in range(4):
            perm = torch.randperm(B)
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, entropy, new_val = model.evaluate_actions(
                    f_base[idx], f_priv[idx], f_hmap[idx], f_lvel[idx], f_act[idx]
                )
                ratio = torch.exp(new_logp - f_logp[idx])
                surr1 = ratio * f_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * f_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * ((new_val - f_ret[idx]) ** 2).mean()
                ent_loss = -0.005 * entropy.mean()
                loss = pi_loss + 0.5 * v_loss + ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        mean_rew = float(np.mean(completed_rewards[-40:])) if completed_rewards else float(buf_rew.sum(0).mean())
        fall_rate = (completed_falls / max(1, completed_eps)) * 100.0
        elapsed = time.perf_counter() - t_start
        fps = (it * B) / elapsed
        if it % 10 == 0 or it == 1 or it == num_iters:
            print(
                f"[Phase1 It {it:3d}/{num_iters}] curr={curr:.2f} "
                f"ep_rew={mean_rew:6.2f} fall={fall_rate:4.1f}% "
                f"std={torch.exp(model.log_std).mean().item():.2f} fps={fps:,.0f}"
            )
            completed_falls = 0
            completed_eps = 0

        if mean_rew >= best_mean_rew:
            best_mean_rew = mean_rew
            torch.save(
                {"model": model.state_dict(), "iter": it, "mean_rew": mean_rew},
                ckpt_path,
            )

    vec_env.close()
    print(f"Saved Phase 1 Teacher checkpoint to {ckpt_path} (best_mean_rew={best_mean_rew:.2f})")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-iters", type=int, default=120)
    parser.add_argument("--steps-per-env", type=int, default=128)
    parser.add_argument("--out", type=str, default="checkpoints/phase1_teacher.pt")
    args = parser.parse_args()
    train_phase1(
        num_envs=args.num_envs,
        num_iters=args.num_iters,
        steps_per_env=args.steps_per_env,
        out_ckpt=args.out,
    )
