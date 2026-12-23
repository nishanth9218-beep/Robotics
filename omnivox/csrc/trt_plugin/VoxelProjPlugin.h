#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

namespace omnivox::trt {

// TensorRT IPluginV2DynamicExt wrapper for the fused 3D voxel bilinear projection kernel.
// Allows Jetson AGX Orin TensorRT engines (.engine) to run the exact custom CUDA kernel
// natively inside the TensorRT execution graph with FP16/FP32 support.
class VoxelProjPlugin final : public nvinfer1::IPluginV2DynamicExt {
public:
    VoxelProjPlugin(
        int nx, int ny, int nz,
        float x_min, float y_min, float z_min,
        float dx, float dy, float dz, float min_depth
    );
    VoxelProjPlugin(const void* data, size_t length);
    ~VoxelProjPlugin() override = default;

    int getNbOutputs() const noexcept override { return 1; }
    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs, int nbInputs,
        nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override;

    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs
    ) noexcept override;

    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs
    ) noexcept override {}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs
    ) const noexcept override { return 0; } // Zero intermediate workspace memory

    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream
    ) noexcept override;

    nvinfer1::DataType getOutputDataType(
        int index, const nvinfer1::DataType* inputTypes, int nbInputs
    ) const noexcept override {
        return inputTypes[0];
    }

    const char* getPluginType() const noexcept override { return "OmniVoxVoxelProj"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void setPluginNamespace(const char* ns) noexcept override { namespace_ = ns; }
    const char* getPluginNamespace() const noexcept override { return namespace_.c_str(); }
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;

private:
    int nx_, ny_, nz_;
    float x_min_, y_min_, z_min_;
    float dx_, dy_, dz_, min_depth_;
    std::string namespace_;
};

} // namespace omnivox::trt
