from __future__ import annotations

from pathlib import Path

import onnx
import torch
import torch.nn as nn

from omnivox.config import OmniVoxConfig
from omnivox.data.camera_rig import build_surround_ego2feat
from omnivox.models.omnivox_net import OmniVoxNet


class _OmniVoxONNXWrapper(nn.Module):
    """Flattens dataclass outputs to a tuple for clean ONNX/TensorRT tracing."""

    def __init__(self, model: OmniVoxNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, images: torch.Tensor, ego2feat: torch.Tensor, ego_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(images, ego2feat, ego_state, use_cuda_kernel=False)
        return out.occ_logits, out.bev_flow, out.trajectories, out.mode_logits


def export_to_onnx(
    model: OmniVoxNet,
    cfg: OmniVoxConfig,
    onnx_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Exports OmniVoxNet to a verified ONNX graph ready for TensorRT conversion."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    wrapper = _OmniVoxONNXWrapper(model_cpu)

    dummy_imgs = torch.randn(1, cfg.num_cameras, 3, cfg.image_height, cfg.image_width)
    dummy_proj = build_surround_ego2feat(
        cfg.image_height, cfg.image_width, cfg.downsample_stride, device="cpu"
    ).unsqueeze(0)
    dummy_state = torch.zeros(1, 4)

    torch.onnx.export(
        wrapper,
        (dummy_imgs, dummy_proj, dummy_state),
        str(out_path),
        input_names=["images", "ego2feat", "ego_state"],
        output_names=["occ_logits", "bev_flow", "trajectories", "mode_logits"],
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return out_path


def write_orin_trtexec_script(
    onnx_path: str | Path,
    engine_path: str | Path,
    script_path: str | Path,
    fp16: bool = True,
    int8: bool = False,
) -> Path:
    """Generates a Jetson AGX Orin `trtexec` build & profiling script."""
    sp = Path(script_path)
    sp.parent.mkdir(parents=True, exist_ok=True)
    flags = [
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--memPoolSize=workspace:4096MiB",
        "--useCudaGraph",
        "--noDataTransfers",
        "--profilingVerbosity=detailed",
        "--avgRuns=200",
    ]
    if fp16:
        flags.append("--fp16")
    if int8:
        flags.append("--int8")

    content = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "# Optional: build custom TensorRT plugin on Jetson AGX Orin (SM 87)\n"
        "# cmake -S csrc/trt_plugin -B csrc/trt_plugin/build && cmake --build csrc/trt_plugin/build -j\n\n"
        "trtexec \\\n  " + " \\\n  ".join(flags) + "\n"
    )
    sp.write_text(content, encoding="utf-8")
    sp.chmod(0o755)
    return sp
