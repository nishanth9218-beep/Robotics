"""Sim-to-Real Domain Randomization for MuJoCo vision and physics.

Supports scene-level lighting randomization (key/fill/headlight intensity,
color temperature, shadow/direction, surface reflectance), camera extrinsic
jitter, RGB-D sensor noise (brightness/contrast/gamma/depth dropout), and
physics friction/mass perturbations.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np


LIGHTING_PRESETS: Dict[str, Dict[str, object]] = {
    "nominal": {
        "key_diffuse": [0.75, 0.75, 0.72],
        "key_dir": [-0.15, -0.15, -1.0],
        "fill_diffuse": [0.30, 0.32, 0.36],
        "head_diffuse": [0.55, 0.55, 0.55],
        "head_ambient": [0.28, 0.28, 0.28],
    },
    "dim_warehouse": {
        "key_diffuse": [0.24, 0.25, 0.28],
        "key_dir": [0.25, -0.35, -0.9],
        "fill_diffuse": [0.08, 0.09, 0.12],
        "head_diffuse": [0.20, 0.20, 0.22],
        "head_ambient": [0.10, 0.11, 0.13],
    },
    "harsh_warm": {
        "key_diffuse": [1.25, 1.02, 0.72],
        "key_dir": [-0.45, 0.35, -0.82],
        "fill_diffuse": [0.18, 0.15, 0.12],
        "head_diffuse": [0.40, 0.35, 0.28],
        "head_ambient": [0.18, 0.14, 0.10],
    },
    "cool_spotlight": {
        "key_diffuse": [0.85, 1.05, 1.30],
        "key_dir": [0.40, 0.20, -0.89],
        "fill_diffuse": [0.12, 0.18, 0.28],
        "head_diffuse": [0.25, 0.30, 0.40],
        "head_ambient": [0.10, 0.14, 0.22],
    },
}


@dataclasses.dataclass
class RandomizationSnapshot:
    """Captured lighting and sensor randomization parameters for logging/UI."""

    preset: str = "nominal"
    key_intensity: float = 1.0
    ambient_level: float = 0.28
    color_temp_shift: float = 0.0
    rgb_brightness: float = 1.0
    rgb_contrast: float = 1.0
    rgb_gamma: float = 1.0
    depth_noise_std_m: float = 0.0015
    depth_dropout_prob: float = 0.01


class DomainRandomizer:
    """Applies sim-to-real lighting, camera, sensor, and physics randomization."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def apply_lighting_preset(
        self,
        model: mujoco.MjModel,
        preset: str = "nominal",
    ) -> RandomizationSnapshot:
        """Apply a deterministic lighting preset or 'random' extreme lighting."""
        if preset == "random":
            return self.randomize_scene_lighting(model)

        cfg = LIGHTING_PRESETS.get(preset, LIGHTING_PRESETS["nominal"])
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        fill_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "fill_light")

        if key_id >= 0:
            model.light_diffuse[key_id] = np.asarray(cfg["key_diffuse"], dtype=np.float32)
            d = np.asarray(cfg["key_dir"], dtype=np.float64)
            model.light_dir[key_id] = d / np.linalg.norm(d)
            model.light_castshadow[key_id] = 1
        if fill_id >= 0:
            model.light_diffuse[fill_id] = np.asarray(cfg["fill_diffuse"], dtype=np.float32)

        model.vis.headlight.diffuse[:] = np.asarray(cfg["head_diffuse"], dtype=np.float32)
        model.vis.headlight.ambient[:] = np.asarray(cfg["head_ambient"], dtype=np.float32)

        return RandomizationSnapshot(
            preset=preset,
            key_intensity=float(np.mean(cfg["key_diffuse"])),
            ambient_level=float(np.mean(cfg["head_ambient"])),
        )

    def randomize_scene_lighting(
        self,
        model: mujoco.MjModel,
        extreme: bool = False,
    ) -> RandomizationSnapshot:
        """Randomize MuJoCo lights, headlight, shadows, and table reflectance."""
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        fill_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "fill_light")

        lo_i, hi_i = (0.18, 1.45) if extreme else (0.30, 1.25)
        key_int = float(self.rng.uniform(lo_i, hi_i))
        temp_shift = float(self.rng.uniform(-0.28, 0.28))  # +warm, -cool
        key_rgb = np.clip(
            np.array([1.0 + temp_shift, 1.0, 1.0 - temp_shift], dtype=np.float32) * key_int,
            0.05,
            1.6,
        )

        dir_xy = self.rng.uniform(-0.65, 0.65, size=2)
        key_dir = np.array([dir_xy[0], dir_xy[1], -1.0], dtype=np.float64)
        key_dir /= np.linalg.norm(key_dir)

        if key_id >= 0:
            model.light_diffuse[key_id] = key_rgb
            model.light_specular[key_id] = np.clip(key_rgb * 0.35, 0.0, 0.6)
            model.light_dir[key_id] = key_dir
            model.light_pos[key_id] = np.array(
                [self.rng.uniform(-0.5, 0.9), self.rng.uniform(-0.6, 0.6), self.rng.uniform(1.1, 2.0)]
            )
            model.light_castshadow[key_id] = int(self.rng.random() > 0.15)

        if fill_id >= 0:
            fill_int = float(self.rng.uniform(0.05, 0.50))
            fill_shift = float(self.rng.uniform(-0.2, 0.2))
            model.light_diffuse[fill_id] = np.clip(
                np.array([1.0 + fill_shift, 1.0, 1.0 - fill_shift], dtype=np.float32) * fill_int,
                0.02,
                0.8,
            )

        amb = float(self.rng.uniform(0.08, 0.42))
        head_d = float(self.rng.uniform(0.18, 0.72))
        model.vis.headlight.ambient[:] = [amb, amb * self.rng.uniform(0.9, 1.1), amb * self.rng.uniform(0.9, 1.1)]
        model.vis.headlight.diffuse[:] = [head_d, head_d, head_d]

        # Slight table texture reflectance / tint jitter
        mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "table_mat")
        if mat_id >= 0:
            model.mat_reflectance[mat_id] = float(self.rng.uniform(0.0, 0.25))
            tint = self.rng.uniform(0.84, 1.08, size=3)
            model.mat_rgba[mat_id, :3] = np.clip(tint, 0.5, 1.0)

        return RandomizationSnapshot(
            preset="random_extreme" if extreme else "random",
            key_intensity=key_int,
            ambient_level=amb,
            color_temp_shift=temp_shift,
            rgb_brightness=float(self.rng.uniform(0.75, 1.28) if extreme else self.rng.uniform(0.85, 1.18)),
            rgb_contrast=float(self.rng.uniform(0.80, 1.25)),
            rgb_gamma=float(self.rng.uniform(0.85, 1.20)),
            depth_noise_std_m=float(self.rng.uniform(0.0008, 0.0030)),
            depth_dropout_prob=float(self.rng.uniform(0.005, 0.025)),
        )

    def randomize_physics_and_cameras(
        self,
        model: mujoco.MjModel,
        item_body_names: Tuple[str, ...] | list[str],
        cam_pos_jitter_m: float = 0.004,
        cam_rot_jitter_rad: float = 0.015,
    ) -> None:
        """Apply realistic sim-to-real mass, friction, and camera extrinsics jitter."""
        for bname in item_body_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                scale = float(self.rng.uniform(0.80, 1.25))
                model.body_mass[bid] *= scale
                model.body_inertia[bid] *= scale

        # Jitter contact friction slightly on geoms
        for gid in range(model.ngeom):
            if model.geom_contype[gid] > 0:
                model.geom_friction[gid, 0] *= float(self.rng.uniform(0.85, 1.15))

        # Slight camera mounting perturbation for overhead_cam
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
        if cid >= 0 and cam_pos_jitter_m > 0.0:
            model.cam_pos[cid] += self.rng.uniform(-cam_pos_jitter_m, cam_pos_jitter_m, size=3)
            axis = self.rng.normal(size=3)
            norm = float(np.linalg.norm(axis))
            if norm > 1e-6:
                axis /= norm
                ang = float(self.rng.uniform(-cam_rot_jitter_rad, cam_rot_jitter_rad))
                dq = np.array([np.cos(ang / 2.0), *(np.sin(ang / 2.0) * axis)], dtype=np.float64)
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, model.cam_quat[cid], dq)
                model.cam_quat[cid] = q_out

    def augment_rgbd(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        snap: Optional[RandomizationSnapshot] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply camera photometric & depth sensor noise to rendered RGB-D."""
        if snap is None:
            snap = RandomizationSnapshot()

        img = rgb.astype(np.float32) / 255.0
        # Gamma + contrast + brightness
        img = np.power(np.clip(img, 1e-4, 1.0), snap.rgb_gamma)
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * snap.rgb_contrast + mean
        img = img * snap.rgb_brightness
        img += self.rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
        rgb_out = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        d_out = depth.astype(np.float32).copy()
        if snap.depth_noise_std_m > 0:
            d_out += self.rng.normal(0.0, snap.depth_noise_std_m, size=d_out.shape).astype(np.float32)
        if snap.depth_dropout_prob > 0:
            drop_mask = self.rng.random(d_out.shape) < snap.depth_dropout_prob
            d_out[drop_mask] = 0.0
        return rgb_out, d_out
