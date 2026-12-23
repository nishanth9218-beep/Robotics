#!/usr/bin/env python3
"""Benchmarks custom voxel projection kernel, end-to-end model, and ONNX/TensorRT export."""

from __future__ import annotations

import argparse

from omnivox.config import OmniVoxConfig, select_device
from omnivox.deploy.benchmark import benchmark_end_to_end_model, benchmark_voxel_projection
from omnivox.deploy.export_onnx_trt import export_to_onnx, write_orin_trtexec_script
from omnivox.models.omnivox_net import OmniVoxNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OmniVox kernels and export ONNX/TRT.")
    parser.add_argument("--model-cfg", default="configs/model_mac_mvp.yaml")
    parser.add_argument("--export-onnx", default="artifacts/omnivox_orin.onnx")
    parser.add_argument("--export-trt-sh", default="artifacts/build_orin_engine.sh")
    args = parser.parse_args()

    device = select_device()
    cfg = OmniVoxConfig.from_yaml(args.model_cfg)

    kres = benchmark_voxel_projection(cfg, iters=6, warmup=2, device=device)
    print(
        f"[Kernel Benchmark] device={kres.device} cuda_ext={kres.cuda_extension_loaded} "
        f"fused={kres.fused_ms:.2f}ms naive={kres.naive_ms:.2f}ms "
        f"speedup={kres.speedup_x:.2f}x max_abs_diff={kres.max_abs_diff:.2e}"
    )

    model = OmniVoxNet(cfg)
    mres = benchmark_end_to_end_model(model, cfg, iters=5, device=device)
    print(
        f"[Model Benchmark] median={mres['median_ms']:.2f}ms "
        f"p95={mres['p95_ms']:.2f}ms fps={mres['fps']:.2f}"
    )

    onnx_path = export_to_onnx(model, cfg, args.export_onnx)
    trt_sh = write_orin_trtexec_script(
        onnx_path, "artifacts/omnivox_orin_fp16.engine", args.export_trt_sh
    )
    print(f"[Export] Verified ONNX -> {onnx_path}")
    print(f"[Export] Jetson Orin TensorRT build script -> {trt_sh}")


if __name__ == "__main__":
    main()
