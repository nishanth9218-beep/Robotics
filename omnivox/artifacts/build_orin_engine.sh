#!/usr/bin/env bash
set -euo pipefail

# Optional: build custom TensorRT plugin on Jetson AGX Orin (SM 87)
# cmake -S csrc/trt_plugin -B csrc/trt_plugin/build && cmake --build csrc/trt_plugin/build -j

trtexec \
  --onnx=artifacts/omnivox_orin.onnx \
  --saveEngine=artifacts/omnivox_orin_fp16.engine \
  --memPoolSize=workspace:4096MiB \
  --useCudaGraph \
  --noDataTransfers \
  --profilingVerbosity=detailed \
  --avgRuns=200 \
  --fp16
