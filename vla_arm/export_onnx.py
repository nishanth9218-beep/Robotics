"""Export PointCloudVLA to ONNX (+ FP16) and benchmark end-to-end inference latency."""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from .kinematics import ArmIKSolver, make_topdown_pose
from .model import LanguageTokenizer, PointCloudVLA
from .scene_builder import Q_HOME, build_scene_spec


class ONNXPolicyWrapper(nn.Module):
    """Inference-only wrapper exporting (actions, pick_xyz, place_xyz)."""

    def __init__(self, model: PointCloudVLA) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        overhead_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        pointcloud: torch.Tensor,
        proprio: torch.Tensor,
        lang_ids: torch.Tensor,
        lang_mask: torch.Tensor,
    ):
        out = self.model(
            overhead_rgb=overhead_rgb,
            wrist_rgb=wrist_rgb,
            pointcloud=pointcloud,
            proprio=proprio,
            lang_ids=lang_ids,
            lang_mask=lang_mask,
            action_chunk=None,
        )
        return out["actions"], out["pick_xyz"], out["place_xyz"]


def export_to_onnx(
    checkpoint_path: pathlib.Path,
    onnx_path: pathlib.Path,
    fp16_path: pathlib.Path | None = None,
) -> Dict[str, object]:
    """Export trained PointCloudVLA checkpoint to ONNX and verify numerical parity."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    chunk_size = int(ckpt.get("chunk_size", 12))
    model = PointCloudVLA(chunk_size=chunk_size).cpu()
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wrapper = ONNXPolicyWrapper(model).eval()

    oh = torch.rand(1, 3, 96, 128, dtype=torch.float32)
    wr = torch.rand(1, 3, 96, 128, dtype=torch.float32)
    pcd = torch.rand(1, 256, 6, dtype=torch.float32)
    prop = torch.randn(1, 16, dtype=torch.float32)
    tok = LanguageTokenizer()
    lids, lmask = tok.encode_batch(
        ["pick up the red l-bracket and place it in the red bin"],
        device=torch.device("cpu"),
    )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (oh, wr, pcd, prop, lids, lmask),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[
            "overhead_rgb",
            "wrist_rgb",
            "pointcloud",
            "proprio",
            "lang_ids",
            "lang_mask",
        ],
        output_names=["actions", "pick_xyz", "place_xyz"],
        dynamic_axes={
            "overhead_rgb": {0: "batch"},
            "wrist_rgb": {0: "batch"},
            "pointcloud": {0: "batch"},
            "proprio": {0: "batch"},
            "lang_ids": {0: "batch"},
            "lang_mask": {0: "batch"},
            "actions": {0: "batch"},
            "pick_xyz": {0: "batch"},
            "place_xyz": {0: "batch"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        t_act, t_pick, t_place = wrapper(oh, wr, pcd, prop, lids, lmask)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(
        None,
        {
            "overhead_rgb": oh.numpy(),
            "wrist_rgb": wr.numpy(),
            "pointcloud": pcd.numpy(),
            "proprio": prop.numpy(),
            "lang_ids": lids.numpy(),
            "lang_mask": lmask.numpy(),
        },
    )
    max_diff = float(
        max(
            np.max(np.abs(t_act.numpy() - ort_outs[0])),
            np.max(np.abs(t_pick.numpy() - ort_outs[1])),
            np.max(np.abs(t_place.numpy() - ort_outs[2])),
        )
    )

    result: Dict[str, object] = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "max_parity_diff": max_diff,
        "providers_available": ort.get_available_providers(),
    }

    if fp16_path is not None:
        # Export FP16 weights copy for TensorRT / Half-precision edge deployment
        fp16_wrapper = ONNXPolicyWrapper(model).half().eval()
        torch.onnx.export(
            fp16_wrapper,
            (oh.half(), wr.half(), pcd.half(), prop.half(), lids, lmask),
            str(fp16_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=[
                "overhead_rgb",
                "wrist_rgb",
                "pointcloud",
                "proprio",
                "lang_ids",
                "lang_mask",
            ],
            output_names=["actions", "pick_xyz", "place_xyz"],
            dynamo=False,
        )
        result["onnx_fp16_path"] = str(fp16_path)
        result["onnx_fp16_size_mb"] = round(fp16_path.stat().st_size / (1024 * 1024), 2)

    return result


def benchmark_end_to_end(
    onnx_path: pathlib.Path,
    warmup: int = 15,
    iters: int = 80,
) -> Dict[str, object]:
    """Benchmark ONNX Runtime VLA inference + 6-DOF ArmIKSolver latency."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    spec, _ = build_scene_spec(seed=1, num_items=3)
    mj_model = spec.compile()
    ik = ArmIKSolver(mj_model)

    oh = np.random.rand(1, 3, 96, 128).astype(np.float32)
    wr = np.random.rand(1, 3, 96, 128).astype(np.float32)
    pcd = np.random.rand(1, 256, 6).astype(np.float32)
    prop = np.random.randn(1, 16).astype(np.float32)
    tok = LanguageTokenizer()
    lids, lmask = tok.encode("pick up the red l-bracket and place it in the red bin")
    feed = {
        "overhead_rgb": oh,
        "wrist_rgb": wr,
        "pointcloud": pcd,
        "proprio": prop,
        "lang_ids": lids[None, :],
        "lang_mask": lmask[None, :],
    }

    for _ in range(warmup):
        outs = sess.run(None, feed)
        p_t, r_t = make_topdown_pose(0.30, 0.0, 0.12, 0.0)
        ik.solve(p_t, r_t, q_seed=Q_HOME, max_iters=30)

    ort_ms = []
    ik_ms = []
    total_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        t1 = time.perf_counter()
        a0 = outs[0][0, 0]
        p_t, r_t = make_topdown_pose(float(np.clip(a0[0], 0.2, 0.48)), float(np.clip(a0[1], -0.35, 0.35)), float(np.clip(a0[2], 0.02, 0.28)), 0.0)
        ik.solve(p_t, r_t, q_seed=Q_HOME, max_iters=30)
        t2 = time.perf_counter()
        ort_ms.append((t1 - t0) * 1000.0)
        ik_ms.append((t2 - t1) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)

    mean_tot = float(np.mean(total_ms))
    return {
        "iters": iters,
        "onnx_mean_ms": round(float(np.mean(ort_ms)), 2),
        "onnx_p95_ms": round(float(np.percentile(ort_ms, 95)), 2),
        "ik_mean_ms": round(float(np.mean(ik_ms)), 2),
        "end_to_end_mean_ms": round(mean_tot, 2),
        "end_to_end_p95_ms": round(float(np.percentile(total_ms, 95)), 2),
        "control_hz": round(1000.0 / max(mean_tot, 1e-3), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PointCloudVLA to ONNX and benchmark.")
    parser.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_best.pt"))
    parser.add_argument("--onnx", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_policy.onnx"))
    parser.add_argument("--fp16", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_policy_fp16.onnx"))
    args = parser.parse_args()

    exp = export_to_onnx(args.ckpt, args.onnx, args.fp16)
    bench = benchmark_end_to_end(args.onnx)
    report = {"export": exp, "benchmark": bench}
    out_json = args.onnx.with_suffix(".benchmark.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
