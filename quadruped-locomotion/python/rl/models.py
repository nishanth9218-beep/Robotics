"""PyTorch neural architectures matching the C++ 500 Hz inference graph 1-to-1."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import (
    ACTOR_INPUT_DIM,
    HEIGHT_MAP_DIM,
    HIST_FEAT_DIM,
    KIN_FEAT_DIM,
    NUM_JOINTS,
    PRIV_ENV_DIM,
    RMA_AUX_DIM,
    RMA_LATENT_DIM,
    TERRAIN_LATENT_DIM,
)


class PrivilegedEncoder(nn.Module):
    """Phase 1 Teacher: encodes true simulation extrinsics e_t -> z_t (8-D)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(PRIV_ENV_DIM, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, RMA_LATENT_DIM),
        )

    def forward(self, priv_env: torch.Tensor) -> torch.Tensor:
        return self.net(priv_env)


class RMAHistoryEncoder(nn.Module):
    """Phase 2 Student / C++ Online Module: 1D-CNN over last 50 ms (25 ticks @ 500 Hz)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(HIST_FEAT_DIM, 64, kernel_size=5, stride=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, stride=2)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, stride=2)
        self.fc1 = nn.Linear(64 * 4, 64)
        self.fc_latent = nn.Linear(64, RMA_LATENT_DIM)
        self.fc_aux = nn.Linear(64, RMA_AUX_DIM)

    def forward(self, hist_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # hist_window: (B, 57, 25)
        x = F.elu(self.conv1(hist_window))
        x = F.elu(self.conv2(x))
        x = F.elu(self.conv3(x))
        x = x.reshape(x.shape[0], -1)
        h = F.elu(self.fc1(x))
        return self.fc_latent(h), self.fc_aux(h)


class BlindTerrainEstimator(nn.Module):
    """Blind proprioceptive height-map estimator + 16-D terrain latent encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(HIST_FEAT_DIM, 48, kernel_size=5, stride=2)
        self.conv2 = nn.Conv1d(48, 48, kernel_size=5, stride=2)
        self.fc1 = nn.Linear(48 * 4 + KIN_FEAT_DIM, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_hmap = nn.Linear(64, HEIGHT_MAP_DIM)
        self.fc_proj = nn.Linear(HEIGHT_MAP_DIM, TERRAIN_LATENT_DIM)

    def forward(
        self, hist_window: torch.Tensor, kin_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.elu(self.conv1(hist_window))
        x = F.elu(self.conv2(x))
        x = torch.cat([x.reshape(x.shape[0], -1), kin_feat], dim=-1)
        h = F.elu(self.fc1(x))
        h = F.elu(self.fc2(h))
        hmap = self.fc_hmap(h)
        terrain_latent = F.elu(self.fc_proj(hmap))
        return hmap, terrain_latent

    def encode_ground_truth_hmap(self, gt_hmap: torch.Tensor) -> torch.Tensor:
        """Used by Phase 1 Teacher actor/critic before Phase 2 blind distillation."""
        return F.elu(self.fc_proj(gt_hmap))


class ActorMLP(nn.Module):
    """Policy backbone matching C++ ActorMLP (69 -> 256 -> 128 -> 64 -> 12)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(ACTOR_INPUT_DIM, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.out = nn.Linear(64, NUM_JOINTS)

    def forward(
        self,
        base_obs: torch.Tensor,
        z_latent: torch.Tensor,
        terrain_latent: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([base_obs, z_latent, terrain_latent], dim=-1)
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        x = F.elu(self.fc3(x))
        return self.out(x)


class AsymmetricTeacherCritic(nn.Module):
    """Phase 1 PPO Actor-Critic with privileged extrinsics & true local terrain."""

    def __init__(self) -> None:
        super().__init__()
        self.priv_encoder = PrivilegedEncoder()
        self.terrain_estimator = BlindTerrainEstimator()
        self.actor = ActorMLP()
        self.log_std = nn.Parameter(torch.full((NUM_JOINTS,), -1.15))

        # Asymmetric critic gets base_obs(45) + priv_env(14) + gt_hmap(99) + base_lin_vel(3) = 161
        self.critic = nn.Sequential(
            nn.Linear(45 + PRIV_ENV_DIM + HEIGHT_MAP_DIM + 3, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def act(
        self,
        base_obs: torch.Tensor,
        priv_env: torch.Tensor,
        gt_hmap: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.priv_encoder(priv_env)
        t_lat = self.terrain_estimator.encode_ground_truth_hmap(gt_hmap)
        mean = self.actor(base_obs, z, t_lat)
        if deterministic:
            return mean, torch.zeros(base_obs.shape[0], device=base_obs.device)
        std = torch.exp(self.log_std.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        logp = dist.log_prob(action).sum(dim=-1)
        return action, logp

    def evaluate_critic(
        self,
        base_obs: torch.Tensor,
        priv_env: torch.Tensor,
        gt_hmap: torch.Tensor,
        base_lin_vel: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([base_obs, priv_env, gt_hmap, base_lin_vel], dim=-1)
        return self.critic(x).squeeze(-1)

    def evaluate_actions(
        self,
        base_obs: torch.Tensor,
        priv_env: torch.Tensor,
        gt_hmap: torch.Tensor,
        base_lin_vel: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.priv_encoder(priv_env)
        t_lat = self.terrain_estimator.encode_ground_truth_hmap(gt_hmap)
        mean = self.actor(base_obs, z, t_lat)
        std = torch.exp(self.log_std.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.evaluate_critic(base_obs, priv_env, gt_hmap, base_lin_vel)
        return logp, entropy, value
