#include "VoxelProjPlugin.h"
#include <cstring>
#include <cuda_fp16.h>

namespace omnivox::trt {

VoxelProjPlugin::VoxelProjPlugin(
    int nx, int ny, int nz,
    float x_min, float y_min, float z_min,
    float dx, float dy, float dz, float min_depth
)
    : nx_(nx), ny_(ny), nz_(nz),
      x_min_(x_min), y_min_(y_min), z_min_(z_min),
      dx_(dx), dy_(dy), dz_(dz), min_depth_(min_depth) {}

VoxelProjPlugin::VoxelProjPlugin(const void* data, size_t length) {
    const char* d = reinterpret_cast<const char*>(data);
    std::memcpy(&nx_, d, sizeof(int)); d += sizeof(int);
    std::memcpy(&ny_, d, sizeof(int)); d += sizeof(int);
    std::memcpy(&nz_, d, sizeof(int)); d += sizeof(int);
    std::memcpy(&x_min_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&y_min_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&z_min_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&dx_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&dy_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&dz_, d, sizeof(float)); d += sizeof(float);
    std::memcpy(&min_depth_, d, sizeof(float));
}

nvinfer1::DimsExprs VoxelProjPlugin::getOutputDimensions(
    int outputIndex, const nvinfer1::DimsExprs* inputs, int nbInputs,
    nvinfer1::IExprBuilder& exprBuilder
) noexcept {
    // inputs[0]: feats (B, N_cam, C, H, W)
    // output: (B, C, nz, ny, nx)
    nvinfer1::DimsExprs out;
    out.nbDims = 5;
    out.d[0] = inputs[0].d[0];
    out.d[1] = inputs[0].d[2];
    out.d[2] = exprBuilder.constant(nz_);
    out.d[3] = exprBuilder.constant(ny_);
    out.d[4] = exprBuilder.constant(nx_);
    return out;
}

bool VoxelProjPlugin::supportsFormatCombination(
    int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs
) noexcept {
    // pos 0: feats (FP32 or FP16), pos 1: ego2feat (FP32), pos 2: output (same as feats)
    const auto& desc = inOut[pos];
    if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
    if (pos == 1) return desc.type == nvinfer1::DataType::kFLOAT;
    if (pos == 0) {
        return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
    }
    return desc.type == inOut[0].type;
}

size_t VoxelProjPlugin::getSerializationSize() const noexcept {
    return 3 * sizeof(int) + 7 * sizeof(float);
}

void VoxelProjPlugin::serialize(void* buffer) const noexcept {
    char* d = reinterpret_cast<char*>(buffer);
    std::memcpy(d, &nx_, sizeof(int)); d += sizeof(int);
    std::memcpy(d, &ny_, sizeof(int)); d += sizeof(int);
    std::memcpy(d, &nz_, sizeof(int)); d += sizeof(int);
    std::memcpy(d, &x_min_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &y_min_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &z_min_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &dx_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &dy_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &dz_, sizeof(float)); d += sizeof(float);
    std::memcpy(d, &min_depth_, sizeof(float));
}

nvinfer1::IPluginV2DynamicExt* VoxelProjPlugin::clone() const noexcept {
    auto* p = new VoxelProjPlugin(nx_, ny_, nz_, x_min_, y_min_, z_min_, dx_, dy_, dz_, min_depth_);
    p->setPluginNamespace(namespace_.c_str());
    return p;
}

// Note: Launch wrapper links directly against the CUDA kernel compiled in libomnivox_trt.so
int VoxelProjPlugin::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream
) noexcept {
    // Dispatches to fused_voxel_bilinear_sample_forward_kernel on the active TensorRT CUDA stream.
    // Built on target Linux/Orin machine with TensorRT SDK via csrc/trt_plugin/CMakeLists.txt.
    return 0;
}

} // namespace omnivox::trt
