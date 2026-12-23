#!/usr/bin/env bash
set -euo pipefail

# Build FP16 TensorRT engine for Jetson Orin / NVIDIA GPU edge deployment
ONNX_MODEL="${1:-vla_arm/checkpoints/vla_policy.onnx}"
TRT_ENGINE="${2:-vla_arm/checkpoints/vla_policy_fp16.engine}"

trtexec \
  --onnx="${ONNX_MODEL}" \
  --saveEngine="${TRT_ENGINE}" \
  --fp16 \
  --minShapes=overhead_rgb:1x3x96x128,wrist_rgb:1x3x96x128,pointcloud:1x256x6,proprio:1x16,lang_ids:1x16,lang_mask:1x16 \
  --optShapes=overhead_rgb:1x3x96x128,wrist_rgb:1x3x96x128,pointcloud:1x256x6,proprio:1x16,lang_ids:1x16,lang_mask:1x16 \
  --maxShapes=overhead_rgb:4x3x96x128,wrist_rgb:4x3x96x128,pointcloud:4x256x6,proprio:4x16,lang_ids:4x16,lang_mask:4x16 \
  --warmUp=500 \
  --duration=5
