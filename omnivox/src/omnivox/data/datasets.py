from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from omnivox.config import OmniVoxConfig
from omnivox.data.camera_rig import (
    SceneActor,
    build_surround_ego2feat,
    render_surround_cameras_from_scene,
    voxelize_scene_gt,
)
from omnivox.data.taxonomy import CLASS_TO_ID


def _generate_evasive_trajectory(
    ego_speed: float,
    actors: list[SceneActor],
    horizon_steps: int,
    dt: float,
) -> torch.Tensor:
    """Computes a smooth collision-free expert ego trajectory (T, 2) for supervision."""
    # Check forward corridor [-2.5m, +2.5m] lateral, [0, 32m] longitudinal
    front_blockers = [a for a in actors if 1.0 < a.x < 32.0 and abs(a.y) < 2.2]
    lat_shift = 0.0
    target_speed = ego_speed

    if front_blockers:
        nearest = min(front_blockers, key=lambda a: a.x)
        # Steer away from blocker side (prefer left bypass if clear, else right, else brake)
        left_clear = not any(1.0 < a.x < 28.0 and 1.8 < a.y < 5.5 for a in actors)
        right_clear = not any(1.0 < a.x < 28.0 and -5.5 < a.y < -1.8 for a in actors)
        if nearest.y <= 0.4 and left_clear:
            lat_shift = 3.2
        elif right_clear:
            lat_shift = -3.2
        else:
            target_speed = max(0.0, ego_speed * 0.25)

    pts = []
    for k in range(1, horizon_steps + 1):
        t = k * dt
        s = min(1.0, t / (horizon_steps * dt))
        # Smooth cubic ease for lateral lane shift
        smooth = 3 * s * s - 2 * s * s * s
        v_t = ego_speed + (target_speed - ego_speed) * s
        pts.append([v_t * t, lat_shift * smooth])
    return torch.tensor(pts, dtype=torch.float32)


class _DiskOrSyntheticDataset(Dataset):
    """
    Loads pre-processed `.npz` scene samples from `root_dir` if present,
    otherwise synthesizes deterministic physically-consistent 6-camera + 3D occupancy scenes.
    """

    def __init__(
        self,
        cfg: OmniVoxConfig,
        root_dir: str | Path,
        num_synthetic: int = 48,
        unstructured_mode: bool = False,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.root_dir = Path(root_dir)
        self.unstructured_mode = unstructured_mode
        self.seed = seed
        self.npz_files = (
            sorted(self.root_dir.glob("*.npz")) if self.root_dir.exists() else []
        )
        self.num_samples = len(self.npz_files) if self.npz_files else num_synthetic
        self.ego2feat = build_surround_ego2feat(
            cfg.image_height, cfg.image_width, cfg.downsample_stride
        )

    def __len__(self) -> int:
        return self.num_samples

    def _build_scene_actors(self, rng: np.random.Generator) -> tuple[list[SceneActor], float, bool, float]:
        ego_speed = float(rng.uniform(7.0, 14.0))
        actors: list[SceneActor] = []

        if self.unstructured_mode:
            unmarked = bool(rng.random() < 0.85)
            dust_glare = float(rng.uniform(0.0, 0.30))
            # Erratic auto-rickshaw
            if rng.random() < 0.85:
                side = float(rng.choice([-1.0, 1.0]))
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(10.0, 26.0)),
                        y=side * float(rng.uniform(0.5, 4.0)),
                        z=0.0,
                        length=2.7,
                        width=1.45,
                        height=1.75,
                        yaw=float(rng.uniform(-0.35, 0.35)),
                        vx=float(rng.uniform(3.0, 7.0)),
                        vy=-side * float(rng.uniform(1.2, 2.8)),
                        class_id=CLASS_TO_ID["auto_rickshaw"],
                    )
                )
            # Stray livestock / animal near or crossing road
            if rng.random() < 0.65:
                side = float(rng.choice([-1.0, 1.0]))
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(12.0, 30.0)),
                        y=side * float(rng.uniform(0.0, 4.5)),
                        z=0.0,
                        length=1.8,
                        width=0.9,
                        height=1.35,
                        yaw=float(rng.uniform(-1.5, 1.5)),
                        vx=0.2,
                        vy=-side * float(rng.uniform(0.6, 1.5)),
                        class_id=CLASS_TO_ID["livestock_animal"],
                    )
                )
            # Construction barrier
            if rng.random() < 0.7:
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(15.0, 34.0)),
                        y=float(rng.uniform(-3.5, 3.5)),
                        z=0.0,
                        length=2.2,
                        width=0.8,
                        height=1.1,
                        yaw=0.0,
                        vx=0.0,
                        vy=0.0,
                        class_id=CLASS_TO_ID["construction_barrier"],
                    )
                )
            # Two-wheeler weaving
            if rng.random() < 0.75:
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(6.0, 22.0)),
                        y=float(rng.uniform(-4.5, 4.5)),
                        z=0.0,
                        length=2.0,
                        width=0.85,
                        height=1.45,
                        yaw=float(rng.uniform(-0.25, 0.25)),
                        vx=float(rng.uniform(6.0, 11.0)),
                        vy=float(rng.uniform(-1.5, 1.5)),
                        class_id=CLASS_TO_ID["two_wheeler"],
                    )
                )
        else:
            unmarked = False
            dust_glare = 0.0
            n_cars = int(rng.integers(2, 5))
            for _ in range(n_cars):
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(-18.0, 32.0)),
                        y=float(rng.choice([-3.5, 0.0, 3.5]) + rng.uniform(-0.4, 0.4)),
                        z=0.0,
                        length=4.5,
                        width=1.95,
                        height=1.55,
                        yaw=float(rng.uniform(-0.1, 0.1)),
                        vx=float(rng.uniform(6.0, 14.0)),
                        vy=float(rng.uniform(-0.4, 0.4)),
                        class_id=CLASS_TO_ID["car"],
                    )
                )
            if rng.random() < 0.5:
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(14.0, 32.0)),
                        y=float(rng.uniform(-4.0, 4.0)),
                        z=0.0,
                        length=7.0,
                        width=2.4,
                        height=2.9,
                        yaw=0.0,
                        vx=float(rng.uniform(5.0, 10.0)),
                        vy=0.0,
                        class_id=CLASS_TO_ID["truck"],
                    )
                )
            if rng.random() < 0.5:
                actors.append(
                    SceneActor(
                        x=float(rng.uniform(8.0, 24.0)),
                        y=float(rng.choice([-5.2, 5.2])),
                        z=0.0,
                        length=0.8,
                        width=0.8,
                        height=1.75,
                        yaw=0.0,
                        vx=0.0,
                        vy=float(rng.uniform(-1.0, 1.0)),
                        class_id=CLASS_TO_ID["pedestrian"],
                    )
                )

        return actors, ego_speed, unmarked, dust_glare

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.npz_files:
            data = np.load(self.npz_files[idx])
            return {
                "images": torch.from_numpy(data["images"]).float(),
                "ego2feat": torch.from_numpy(data["ego2feat"]).float(),
                "ego_state": torch.from_numpy(data["ego_state"]).float(),
                "occ_gt": torch.from_numpy(data["occ_gt"]).long(),
                "flow_gt": torch.from_numpy(data["flow_gt"]).float(),
                "traj_gt": torch.from_numpy(data["traj_gt"]).float(),
            }

        rng = np.random.default_rng(self.seed + idx * 997)
        actors, ego_speed, unmarked, dust_glare = self._build_scene_actors(rng)
        images = render_surround_cameras_from_scene(
            actors,
            self.ego2feat,
            image_height=self.cfg.image_height,
            image_width=self.cfg.image_width,
            stride=self.cfg.downsample_stride,
            unmarked_road=unmarked,
            dust_glare=dust_glare,
            rng=rng,
        )
        occ_gt, flow_gt = voxelize_scene_gt(actors, self.cfg.voxel_grid, unmarked_road=unmarked)
        traj_gt = _generate_evasive_trajectory(
            ego_speed, actors, self.cfg.horizon_steps, self.cfg.dt
        )
        ego_state = torch.tensor([ego_speed, 0.0, 0.0, 0.0], dtype=torch.float32)

        return {
            "images": images,
            "ego2feat": self.ego2feat.clone(),
            "ego_state": ego_state,
            "occ_gt": occ_gt,
            "flow_gt": flow_gt,
            "traj_gt": traj_gt,
        }


class Occ3DNuScenesDataset(_DiskOrSyntheticDataset):
    """Occ3D-nuScenes structured urban driving dataset (with synthetic fallback)."""

    def __init__(
        self,
        cfg: OmniVoxConfig,
        root_dir: str | Path = "data/occ3d_nuscenes",
        num_synthetic: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__(
            cfg=cfg,
            root_dir=root_dir,
            num_synthetic=num_synthetic,
            unstructured_mode=False,
            seed=seed,
        )


class IDDUnstructuredDataset(_DiskOrSyntheticDataset):
    """Unstructured Indian road fine-tuning dataset (auto-rickshaws, livestock, unmarked edges)."""

    def __init__(
        self,
        cfg: OmniVoxConfig,
        root_dir: str | Path = "data/idd_3d",
        num_synthetic: int = 48,
        seed: int = 108,
    ) -> None:
        super().__init__(
            cfg=cfg,
            root_dir=root_dir,
            num_synthetic=num_synthetic,
            unstructured_mode=True,
            seed=seed,
        )
