"""PPO Residual RL trainer & C++ TRT1 weight exporter (64D F/T-history + curriculum DR)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from tactile_rt.cpp_bridge import ACT_DIM, OBS_DIM, save_trt1_binary
from tactile_rt.env.usbc_insertion_env import UsbcEnvConfig, UsbcInsertionEnv


class RunningObsNorm:
    """Running mean/variance normalizer exported directly into C++ ResidualMlpPolicy."""

    def __init__(self, shape: int = OBS_DIM, eps: float = 1e-6) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        inv_std = 1.0 / np.sqrt(np.maximum(self.var, 1e-8))
        return np.clip((x - self.mean) * inv_std, -10.0, 10.0)


class ResidualActorCritic(nn.Module):
    """Exact 64 -> 64 -> 64 -> 6 Tanh MLP matching C++ ResidualMlpPolicy."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.85))

        for m in self.actor:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-2].weight, gain=0.01)
        nn.init.zeros_(self.actor[-2].bias)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(self.log_std.clamp(-3.0, -0.7)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.get_value(obs)


def estimate_obs_norm(obs_norm: RunningObsNorm, seed: int = 123) -> None:
    """Measure stationary 64D observation statistics across friction & misalignment range."""
    env = UsbcInsertionEnv(
        UsbcEnvConfig(use_cpp_impedance=True, enable_spiral_search=True),
        seed=seed,
    )
    obs_list = []
    for _ in range(30):
        obs, _ = env.reset()
        for _s in range(env._max_policy_steps):
            obs_list.append(obs.copy())
            obs, _, term, trunc, _ = env.step(np.zeros(ACT_DIM))
            if term or trunc:
                break
    obs_norm.update(np.stack(obs_list, axis=0))


def _worker_loop(conn, seed: int) -> None:
    env = UsbcInsertionEnv(
        UsbcEnvConfig(
            use_cpp_impedance=True,
            enable_spiral_search=True,
        ),
        seed=seed,
    )
    misalign_scale = 0.333
    mu_hi = 0.25
    while True:
        cmd, data = conn.recv()
        if cmd == "set_curriculum":
            misalign_scale, mu_hi = float(data[0]), float(data[1])
        elif cmd == "reset":
            mu = float(env.rng.uniform(0.15, mu_hi))
            obs, info = env.reset(misalign_scale=misalign_scale, friction_mu=mu)
            conn.send((obs, info))
        elif cmd == "step":
            obs, rew, term, trunc, info = env.step(data)
            if term or trunc:
                final_info = dict(info)
                mu = float(env.rng.uniform(0.15, mu_hi))
                obs, _ = env.reset(misalign_scale=misalign_scale, friction_mu=mu)
                conn.send((obs, rew, term, trunc, final_info))
            else:
                conn.send((obs, rew, term, trunc, info))
        elif cmd == "close":
            conn.close()
            break


class VecUsbcEnv:
    def __init__(self, num_envs: int, seed: int) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(num_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child_c, seed + i * 101))
            p.daemon = True
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def set_curriculum(self, scale: float, mu_hi: float) -> None:
        for c in self.conns:
            c.send(("set_curriculum", (scale, mu_hi)))

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        obs = [c.recv()[0] for c in self.conns]
        return np.stack(obs, axis=0)

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        results = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in results], axis=0)
        rews = np.array([r[1] for r in results], dtype=np.float32)
        terms = np.array([r[2] for r in results], dtype=np.bool_)
        truncs = np.array([r[3] for r in results], dtype=np.bool_)
        infos = [r[4] for r in results]
        return obs, rews, terms, truncs, infos

    def close(self) -> None:
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=2.0)


def export_policy_to_path(model: ResidualActorCritic, obs_norm: RunningObsNorm, bin_path: Path) -> None:
    inv_std = 1.0 / np.sqrt(np.maximum(obs_norm.var, 1e-8))
    w0 = model.actor[0].weight.detach().cpu().numpy().astype(np.float64)
    b0 = model.actor[0].bias.detach().cpu().numpy().astype(np.float64)
    w1 = model.actor[2].weight.detach().cpu().numpy().astype(np.float64)
    b1 = model.actor[2].bias.detach().cpu().numpy().astype(np.float64)
    w2 = model.actor[4].weight.detach().cpu().numpy().astype(np.float64)
    b2 = model.actor[4].bias.detach().cpu().numpy().astype(np.float64)
    save_trt1_binary(bin_path, obs_norm.mean, inv_std, w0, b0, w1, b1, w2, b2)


def export_policy(model: ResidualActorCritic, obs_norm: RunningObsNorm, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "usbc_residual_mlp.bin"
    json_path = out_dir / "usbc_residual_mlp.json"

    inv_std = 1.0 / np.sqrt(np.maximum(obs_norm.var, 1e-8))
    w0 = model.actor[0].weight.detach().cpu().numpy().astype(np.float64)
    b0 = model.actor[0].bias.detach().cpu().numpy().astype(np.float64)
    w1 = model.actor[2].weight.detach().cpu().numpy().astype(np.float64)
    b1 = model.actor[2].bias.detach().cpu().numpy().astype(np.float64)
    w2 = model.actor[4].weight.detach().cpu().numpy().astype(np.float64)
    b2 = model.actor[4].bias.detach().cpu().numpy().astype(np.float64)

    save_trt1_binary(bin_path, obs_norm.mean, inv_std, w0, b0, w1, b1, w2, b2)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "obs_mean": obs_norm.mean.tolist(),
                "obs_inv_std": inv_std.tolist(),
                "w0": w0.reshape(-1).tolist(),
                "b0": b0.tolist(),
                "w1": w1.reshape(-1).tolist(),
                "b1": b1.tolist(),
                "w2": w2.reshape(-1).tolist(),
                "b2": b2.tolist(),
            },
            f,
        )
    return bin_path


@dataclass
class TrainConfig:
    num_envs: int = 8
    steps_per_env: int = 480
    total_updates: int = 110
    lr: float = 3e-4
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.0008
    vf_coef: float = 0.5
    update_epochs: int = 6
    minibatch_size: int = 480
    seed: int = 42


def eval_cpp_closed_loop(
    model: ResidualActorCritic,
    obs_norm: RunningObsNorm,
    tmp_bin_path: Path,
    episodes: int = 40,
    seed: int = 2026,
) -> tuple[float, float]:
    """Export current actor to TRT1 and evaluate directly via C++20 InsertionPipeline."""
    export_policy_to_path(model, obs_norm, tmp_bin_path)
    env = UsbcInsertionEnv(
        UsbcEnvConfig(
            use_cpp_impedance=True,
            enable_spiral_search=True,
            cpp_weights_path=str(tmp_bin_path),
        ),
        seed=seed,
    )
    wins = 0
    times = []
    for _ in range(episodes):
        env.reset()
        info = {}
        for _s in range(env._max_policy_steps):
            _, _, term, trunc, info = env.step(None)
            if term or trunc:
                break
        if info.get("success", False):
            wins += 1
            times.append(info["elapsed_s"])
    sr = 100.0 * wins / episodes
    mean_t = float(np.mean(times)) if times else float("nan")
    return sr, mean_t


def train(cfg: TrainConfig, out_dir: Path) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = ResidualActorCritic()
    obs_norm = RunningObsNorm(OBS_DIM)
    estimate_obs_norm(obs_norm, seed=cfg.seed + 7)
    tmp_eval_bin = out_dir / ".eval_tmp.bin"
    init_sr, init_t = eval_cpp_closed_loop(model, obs_norm, tmp_eval_bin, episodes=30, seed=2026)
    print(f"Initial near-zero residual C++ closed-loop eval (full DR): {init_sr:.1f}% ({init_t:.3f}s)")

    vec_env = VecUsbcEnv(cfg.num_envs, cfg.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    batch_size = cfg.num_envs * cfg.steps_per_env
    obs_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs, OBS_DIM), dtype=torch.float32)
    act_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs, ACT_DIM), dtype=torch.float32)
    logp_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs), dtype=torch.float32)
    rew_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs), dtype=torch.float32)
    done_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs), dtype=torch.float32)
    val_buf = torch.zeros((cfg.steps_per_env, cfg.num_envs), dtype=torch.float32)

    raw_obs = vec_env.reset()
    t_start = time.perf_counter()
    best_sr = -1.0
    best_time = 999.0
    bin_path = export_policy(model, obs_norm, out_dir)
    torch.save(model.state_dict(), out_dir / "usbc_residual_actor_critic.pt")

    try:
        for update in range(1, cfg.total_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1.0, float(cfg.total_updates))
            optimizer.param_groups[0]["lr"] = cfg.lr * max(0.1, frac)

            # Curriculum: +-0.2mm -> +-0.6mm over updates 1..30, friction mu_hi 0.25 -> 0.45 over 1..40
            scale = min(1.0, 0.333 + 0.667 * (update - 1) / 30.0)
            mu_hi = min(0.45, 0.25 + 0.20 * (update - 1) / 40.0)
            vec_env.set_curriculum(scale, mu_hi)

            ep_successes = []
            ep_times = []
            for t in range(cfg.steps_per_env):
                norm_obs = obs_norm.normalize(raw_obs)
                obs_t = torch.from_numpy(norm_obs.astype(np.float32))
                obs_buf[t] = obs_t

                with torch.no_grad():
                    action, log_prob, _, value = model.get_action_and_value(obs_t)

                act_np = np.clip(action.numpy(), -1.0, 1.0)
                next_raw_obs, rews, terms, truncs, infos = vec_env.step(act_np)

                act_buf[t] = action
                logp_buf[t] = log_prob
                val_buf[t] = value
                rew_buf[t] = torch.from_numpy(rews)
                dones = np.logical_or(terms, truncs)
                done_buf[t] = torch.from_numpy(dones.astype(np.float32))

                for d, info in zip(dones, infos):
                    if d:
                        ep_successes.append(1.0 if info["success"] else 0.0)
                        if info["success"]:
                            ep_times.append(info["elapsed_s"])
                raw_obs = next_raw_obs

            with torch.no_grad():
                next_norm = torch.from_numpy(obs_norm.normalize(raw_obs).astype(np.float32))
                next_val = model.get_value(next_norm)
                adv_buf = torch.zeros_like(rew_buf)
                last_gae = 0.0
                for t in reversed(range(cfg.steps_per_env)):
                    next_nonterminal = 1.0 - done_buf[t]
                    next_values = next_val if t == cfg.steps_per_env - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * next_values * next_nonterminal - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

            b_obs = obs_buf.reshape(-1, OBS_DIM)
            b_act = act_buf.reshape(-1, ACT_DIM)
            b_logp = logp_buf.reshape(-1)
            b_adv = adv_buf.reshape(-1)
            b_ret = ret_buf.reshape(-1)

            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start:start + cfg.minibatch_size]
                    _, new_logp, ent, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                    ratio = (new_logp - b_logp[mb]).exp()
                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    loss = pg_loss - cfg.ent_coef * ent.mean() + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            sr = float(np.mean(ep_successes)) * 100.0 if ep_successes else 0.0
            mean_t = float(np.mean(ep_times)) if ep_times else float("nan")
            mean_rew = float(rew_buf.sum(dim=0).mean().item()) / 2.0
            elapsed = time.perf_counter() - t_start
            eval_note = ""
            if update >= 35 and (update % 5 == 0 or update == cfg.total_updates):
                det_sr, det_t = eval_cpp_closed_loop(model, obs_norm, tmp_eval_bin, episodes=40, seed=2026)
                eval_note = f" | cpp_eval(full)={det_sr:5.1f}% ({det_t:.3f}s)"
                if det_sr > best_sr or (det_sr == best_sr and not math.isnan(det_t) and det_t < best_time):
                    best_sr = det_sr
                    best_time = det_t
                    bin_path = export_policy(model, obs_norm, out_dir)
                    torch.save(model.state_dict(), out_dir / "usbc_residual_actor_critic.pt")
                    eval_note += " [SAVED BEST]"
            print(
                f"upd={update:02d}/{cfg.total_updates} s={scale:.2f} mu<={mu_hi:.2f} "
                f"rew={mean_rew:6.2f} train_sr={sr:5.1f}% t={mean_t:.3f}s wall={elapsed:.1f}s{eval_note}"
            )
    finally:
        vec_env.close()
        if tmp_eval_bin.exists():
            tmp_eval_bin.unlink()

    print(f"Best full-DR C++ closed-loop eval={best_sr:.1f}% ({best_time:.3f}s). Exported TRT1 weights to {bin_path}")
    return bin_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=110)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    train(TrainConfig(num_envs=args.envs, total_updates=args.updates), args.out_dir)


if __name__ == "__main__":
    main()
