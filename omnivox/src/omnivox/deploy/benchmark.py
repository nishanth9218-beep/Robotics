from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from omnivox.config import OmniVoxConfig, select_device
from omnivox.data.camera_rig import build_surround_ego2feat
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.ops.voxel_projection import (
    fused_voxel_project,
    has_cuda_extension,
    naive_pytorch_voxel_project,
)


@dataclass
class KernelBenchmarkResult:
    device: str
    cuda_extension_loaded: bool
    fused_ms: float
    naive_ms: float
    speedup_x: float
    max_abs_diff: float


def benchmark_voxel_projection(
    cfg: OmniVoxConfig,
    iters: int = 10,
    warmup: int = 3,
    device: torch.device | None = None,
) -> KernelBenchmarkResult:
    """Benchmarks fused voxel projection vs naive PyTorch F.grid_sample baseline."""
    dev = device or select_device()
    Hf = cfg.image_height // cfg.downsample_stride
    Wf = cfg.image_width // cfg.downsample_stride
    feats = torch.randn(1, cfg.num_cameras, cfg.feat_channels, Hf, Wf, device=dev)
    ego2feat = build_surround_ego2feat(
        cfg.image_height, cfg.image_width, cfg.downsample_stride, device=dev
    ).unsqueeze(0)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    for _ in range(warmup):
        out_fused = fused_voxel_project(feats, ego2feat, cfg.voxel_grid)
        out_naive = naive_pytorch_voxel_project(feats, ego2feat, cfg.voxel_grid)
    _sync()

    fused_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out_fused = fused_voxel_project(feats, ego2feat, cfg.voxel_grid)
        _sync()
        fused_times.append((time.perf_counter() - t0) * 1000.0)

    naive_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out_naive = naive_pytorch_voxel_project(feats, ego2feat, cfg.voxel_grid)
        _sync()
        naive_times.append((time.perf_counter() - t0) * 1000.0)

    max_diff = float((out_fused - out_naive).abs().max().item())
    fused_ms = float(np.median(fused_times))
    naive_ms = float(np.median(naive_times))
    return KernelBenchmarkResult(
        device=str(dev),
        cuda_extension_loaded=has_cuda_extension(),
        fused_ms=fused_ms,
        naive_ms=naive_ms,
        speedup_x=naive_ms / max(fused_ms, 1e-6),
        max_abs_diff=max_diff,
    )


def benchmark_end_to_end_model(
    model: OmniVoxNet,
    cfg: OmniVoxConfig,
    iters: int = 10,
    device: torch.device | None = None,
) -> dict[str, float]:
    dev = device or select_device()
    model = model.to(dev).eval()
    imgs = torch.randn(1, cfg.num_cameras, 3, cfg.image_height, cfg.image_width, device=dev)
    ego2feat = build_surround_ego2feat(
        cfg.image_height, cfg.image_width, cfg.downsample_stride, device=dev
    ).unsqueeze(0)
    ego_state = torch.tensor([[10.0, 0.0, 0.0, 0.0]], device=dev)

    with torch.no_grad():
        for _ in range(3):
            _ = model(imgs, ego2feat, ego_state)
        latencies = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(imgs, ego2feat, ego_state)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(latencies))
    return {
        "median_ms": med_ms,
        "fps": 1000.0 / max(med_ms, 1e-6),
        "p95_ms": float(np.percentile(latencies, 95)),
    }
