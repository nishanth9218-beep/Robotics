#include <torch/extension.h>

namespace omnivox {

torch::Tensor fused_voxel_bilinear_sample_forward_cuda(
    torch::Tensor feats,
    torch::Tensor ego2feat,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    double x_min,
    double y_min,
    double z_min,
    double dx,
    double dy,
    double dz,
    double min_depth
);

torch::Tensor fused_voxel_bilinear_sample_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor ego2feat,
    int64_t n_cam,
    int64_t h,
    int64_t w,
    double x_min,
    double y_min,
    double z_min,
    double dx,
    double dy,
    double dz,
    double min_depth
);

} // namespace omnivox

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_voxel_bilinear_sample_forward",
        &omnivox::fused_voxel_bilinear_sample_forward_cuda,
        "Fused 3D voxel projection + multi-camera bilinear sampling forward (CUDA)"
    );
    m.def(
        "fused_voxel_bilinear_sample_backward",
        &omnivox::fused_voxel_bilinear_sample_backward_cuda,
        "Fused 3D voxel projection + multi-camera bilinear sampling backward (CUDA)"
    );
}
