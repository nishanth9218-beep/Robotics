#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/AccumulateType.h>

#define MAX_CAMS 12

namespace omnivox {

template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t val) {
    return static_cast<float>(val);
}

template <typename scalar_t>
__global__ void fused_voxel_bilinear_sample_forward_kernel(
    const scalar_t* __restrict__ feats,      // (B, N_cam, C, H, W)
    const float* __restrict__ ego2feat,      // (B, N_cam, 4, 4)
    scalar_t* __restrict__ out,              // (B, C, Z, Y, X)
    const int B,
    const int N_cam,
    const int C,
    const int H,
    const int W,
    const int Z,
    const int Y,
    const int X,
    const float x_min,
    const float y_min,
    const float z_min,
    const float dx,
    const float dy,
    const float dz,
    const float min_depth
) {
    // Load ego2feat matrices for batch b into shared memory (up to MAX_CAMS)
    __shared__ float s_proj[MAX_CAMS * 12]; // only need first 3 rows of 4x4

    const int bz = blockIdx.z;
    const int b = bz / Z;
    const int z = bz % Z;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int n_proj_elems = N_cam * 12;
    const float* b_proj = ego2feat + b * N_cam * 16;
    for (int i = tid; i < n_proj_elems; i += blockDim.x * blockDim.y) {
        int cam = i / 12;
        int elem = i % 12;
        s_proj[i] = b_proj[cam * 16 + elem];
    }
    __syncthreads();

    if (x >= X || y >= Y || z >= Z || b >= B) {
        return;
    }

    // Voxel center in ego frame
    const float px = x_min + (static_cast<float>(x) + 0.5f) * dx;
    const float py = y_min + (static_cast<float>(y) + 0.5f) * dy;
    const float pz = z_min + (static_cast<float>(z) + 0.5f) * dz;

    int valid_cams[MAX_CAMS];
    int u0_arr[MAX_CAMS], v0_arr[MAX_CAMS];
    int u1_arr[MAX_CAMS], v1_arr[MAX_CAMS];
    float w00_arr[MAX_CAMS], w01_arr[MAX_CAMS], w10_arr[MAX_CAMS], w11_arr[MAX_CAMS];
    int valid_cnt = 0;

    const float max_u = static_cast<float>(W - 1);
    const float max_v = static_cast<float>(H - 1);

    #pragma unroll
    for (int cam = 0; cam < MAX_CAMS; ++cam) {
        if (cam >= N_cam) break;
        const float* M = &s_proj[cam * 12];
        const float u_h = M[0] * px + M[1] * py + M[2]  * pz + M[3];
        const float v_h = M[4] * px + M[5] * py + M[6]  * pz + M[7];
        const float d   = M[8] * px + M[9] * py + M[10] * pz + M[11];

        if (d > min_depth) {
            const float inv_d = 1.0f / d;
            const float u = u_h * inv_d;
            const float v = v_h * inv_d;
            if (u >= 0.0f && u <= max_u && v >= 0.0f && v <= max_v) {
                const int u0 = static_cast<int>(floorf(u));
                const int v0 = static_cast<int>(floorf(v));
                const int u1 = (u0 + 1 < W) ? (u0 + 1) : (W - 1);
                const int v1 = (v0 + 1 < H) ? (v0 + 1) : (H - 1);
                const float du = u - static_cast<float>(u0);
                const float dv = v - static_cast<float>(v0);

                valid_cams[valid_cnt] = cam;
                u0_arr[valid_cnt] = u0;
                v0_arr[valid_cnt] = v0;
                u1_arr[valid_cnt] = u1;
                v1_arr[valid_cnt] = v1;
                w00_arr[valid_cnt] = (1.0f - du) * (1.0f - dv);
                w01_arr[valid_cnt] = du * (1.0f - dv);
                w10_arr[valid_cnt] = (1.0f - du) * dv;
                w11_arr[valid_cnt] = du * dv;
                ++valid_cnt;
            }
        }
    }

    const int voxel_offset = ((z * Y + y) * X + x);
    const int voxel_stride = Z * Y * X;
    const int out_base = b * C * voxel_stride + voxel_offset;

    if (valid_cnt == 0) {
        for (int c = 0; c < C; ++c) {
            out[out_base + c * voxel_stride] = static_cast<scalar_t>(0.0f);
        }
        return;
    }

    const float inv_cnt = 1.0f / static_cast<float>(valid_cnt);
    const int hw = H * W;
    const int chw = C * hw;

    for (int c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < valid_cnt; ++k) {
            const int cam = valid_cams[k];
            const scalar_t* feat_ptr = feats + ((b * N_cam + cam) * chw + c * hw);
            const int u0 = u0_arr[k], v0 = v0_arr[k];
            const int u1 = u1_arr[k], v1 = v1_arr[k];

            const float f00 = to_float(feat_ptr[v0 * W + u0]);
            const float f01 = to_float(feat_ptr[v0 * W + u1]);
            const float f10 = to_float(feat_ptr[v1 * W + u0]);
            const float f11 = to_float(feat_ptr[v1 * W + u1]);

            acc += w00_arr[k] * f00 + w01_arr[k] * f01 + w10_arr[k] * f10 + w11_arr[k] * f11;
        }
        out[out_base + c * voxel_stride] = static_cast<scalar_t>(acc * inv_cnt);
    }
}

template <typename scalar_t>
__global__ void fused_voxel_bilinear_sample_backward_kernel(
    const scalar_t* __restrict__ grad_out,   // (B, C, Z, Y, X)
    const float* __restrict__ ego2feat,      // (B, N_cam, 4, 4)
    scalar_t* __restrict__ grad_feats,       // (B, N_cam, C, H, W)
    const int B,
    const int N_cam,
    const int C,
    const int H,
    const int W,
    const int Z,
    const int Y,
    const int X,
    const float x_min,
    const float y_min,
    const float z_min,
    const float dx,
    const float dy,
    const float dz,
    const float min_depth
) {
    __shared__ float s_proj[MAX_CAMS * 12];

    const int bz = blockIdx.z;
    const int b = bz / Z;
    const int z = bz % Z;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int n_proj_elems = N_cam * 12;
    const float* b_proj = ego2feat + b * N_cam * 16;
    for (int i = tid; i < n_proj_elems; i += blockDim.x * blockDim.y) {
        int cam = i / 12;
        int elem = i % 12;
        s_proj[i] = b_proj[cam * 16 + elem];
    }
    __syncthreads();

    if (x >= X || y >= Y || z >= Z || b >= B) {
        return;
    }

    const float px = x_min + (static_cast<float>(x) + 0.5f) * dx;
    const float py = y_min + (static_cast<float>(y) + 0.5f) * dy;
    const float pz = z_min + (static_cast<float>(z) + 0.5f) * dz;

    int valid_cams[MAX_CAMS];
    int u0_arr[MAX_CAMS], v0_arr[MAX_CAMS];
    int u1_arr[MAX_CAMS], v1_arr[MAX_CAMS];
    float w00_arr[MAX_CAMS], w01_arr[MAX_CAMS], w10_arr[MAX_CAMS], w11_arr[MAX_CAMS];
    int valid_cnt = 0;

    const float max_u = static_cast<float>(W - 1);
    const float max_v = static_cast<float>(H - 1);

    #pragma unroll
    for (int cam = 0; cam < MAX_CAMS; ++cam) {
        if (cam >= N_cam) break;
        const float* M = &s_proj[cam * 12];
        const float u_h = M[0] * px + M[1] * py + M[2]  * pz + M[3];
        const float v_h = M[4] * px + M[5] * py + M[6]  * pz + M[7];
        const float d   = M[8] * px + M[9] * py + M[10] * pz + M[11];

        if (d > min_depth) {
            const float inv_d = 1.0f / d;
            const float u = u_h * inv_d;
            const float v = v_h * inv_d;
            if (u >= 0.0f && u <= max_u && v >= 0.0f && v <= max_v) {
                const int u0 = static_cast<int>(floorf(u));
                const int v0 = static_cast<int>(floorf(v));
                const int u1 = (u0 + 1 < W) ? (u0 + 1) : (W - 1);
                const int v1 = (v0 + 1 < H) ? (v0 + 1) : (H - 1);
                const float du = u - static_cast<float>(u0);
                const float dv = v - static_cast<float>(v0);

                valid_cams[valid_cnt] = cam;
                u0_arr[valid_cnt] = u0;
                v0_arr[valid_cnt] = v0;
                u1_arr[valid_cnt] = u1;
                v1_arr[valid_cnt] = v1;
                w00_arr[valid_cnt] = (1.0f - du) * (1.0f - dv);
                w01_arr[valid_cnt] = du * (1.0f - dv);
                w10_arr[valid_cnt] = (1.0f - du) * dv;
                w11_arr[valid_cnt] = du * dv;
                ++valid_cnt;
            }
        }
    }

    if (valid_cnt == 0) return;

    const float inv_cnt = 1.0f / static_cast<float>(valid_cnt);
    const int voxel_stride = Z * Y * X;
    const int out_base = b * C * voxel_stride + ((z * Y + y) * X + x);
    const int hw = H * W;
    const int chw = C * hw;

    for (int c = 0; c < C; ++c) {
        const float g = to_float(grad_out[out_base + c * voxel_stride]) * inv_cnt;
        for (int k = 0; k < valid_cnt; ++k) {
            const int cam = valid_cams[k];
            scalar_t* gf_ptr = grad_feats + ((b * N_cam + cam) * chw + c * hw);
            const int u0 = u0_arr[k], v0 = v0_arr[k];
            const int u1 = u1_arr[k], v1 = v1_arr[k];

            atomicAdd(&gf_ptr[v0 * W + u0], static_cast<scalar_t>(g * w00_arr[k]));
            atomicAdd(&gf_ptr[v0 * W + u1], static_cast<scalar_t>(g * w01_arr[k]));
            atomicAdd(&gf_ptr[v1 * W + u0], static_cast<scalar_t>(g * w10_arr[k]));
            atomicAdd(&gf_ptr[v1 * W + u1], static_cast<scalar_t>(g * w11_arr[k]));
        }
    }
}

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
) {
    TORCH_CHECK(feats.is_cuda(), "feats must be a CUDA tensor");
    TORCH_CHECK(ego2feat.is_cuda(), "ego2feat must be a CUDA tensor");
    TORCH_CHECK(feats.dim() == 5, "feats must have shape (B, N_cam, C, H, W)");
    TORCH_CHECK(ego2feat.dim() == 4, "ego2feat must have shape (B, N_cam, 4, 4)");
    TORCH_CHECK(feats.size(1) <= MAX_CAMS, "N_cam exceeds MAX_CAMS=12");

    const auto B = feats.size(0);
    const auto N_cam = feats.size(1);
    const auto C = feats.size(2);
    const auto H = feats.size(3);
    const auto W = feats.size(4);

    auto feats_contig = feats.contiguous();
    auto ego2feat_f32 = ego2feat.to(torch::kFloat32).contiguous();
    auto out = torch::empty({B, C, nz, ny, nx}, feats.options());

    const dim3 block(32, 4, 1);
    const dim3 grid(
        static_cast<unsigned int>((nx + block.x - 1) / block.x),
        static_cast<unsigned int>((ny + block.y - 1) / block.y),
        static_cast<unsigned int>(B * nz)
    );

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats.scalar_type(), "fused_voxel_bilinear_sample_forward", [&] {
        fused_voxel_bilinear_sample_forward_kernel<scalar_t><<<grid, block>>>(
            feats_contig.data_ptr<scalar_t>(),
            ego2feat_f32.data_ptr<float>(),
            out.data_ptr<scalar_t>(),
            static_cast<int>(B),
            static_cast<int>(N_cam),
            static_cast<int>(C),
            static_cast<int>(H),
            static_cast<int>(W),
            static_cast<int>(nz),
            static_cast<int>(ny),
            static_cast<int>(nx),
            static_cast<float>(x_min),
            static_cast<float>(y_min),
            static_cast<float>(z_min),
            static_cast<float>(dx),
            static_cast<float>(dy),
            static_cast<float>(dz),
            static_cast<float>(min_depth)
        );
    });

    return out;
}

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
) {
    TORCH_CHECK(grad_out.is_cuda(), "grad_out must be a CUDA tensor");
    TORCH_CHECK(ego2feat.is_cuda(), "ego2feat must be a CUDA tensor");

    const auto B = grad_out.size(0);
    const auto C = grad_out.size(1);
    const auto nz = grad_out.size(2);
    const auto ny = grad_out.size(3);
    const auto nx = grad_out.size(4);

    auto grad_out_contig = grad_out.contiguous();
    auto ego2feat_f32 = ego2feat.to(torch::kFloat32).contiguous();
    auto grad_feats = torch::zeros({B, n_cam, C, h, w}, grad_out.options());

    const dim3 block(32, 4, 1);
    const dim3 grid(
        static_cast<unsigned int>((nx + block.x - 1) / block.x),
        static_cast<unsigned int>((ny + block.y - 1) / block.y),
        static_cast<unsigned int>(B * nz)
    );

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(grad_out.scalar_type(), "fused_voxel_bilinear_sample_backward", [&] {
        fused_voxel_bilinear_sample_backward_kernel<scalar_t><<<grid, block>>>(
            grad_out_contig.data_ptr<scalar_t>(),
            ego2feat_f32.data_ptr<float>(),
            grad_feats.data_ptr<scalar_t>(),
            static_cast<int>(B),
            static_cast<int>(n_cam),
            static_cast<int>(C),
            static_cast<int>(h),
            static_cast<int>(w),
            static_cast<int>(nz),
            static_cast<int>(ny),
            static_cast<int>(nx),
            static_cast<float>(x_min),
            static_cast<float>(y_min),
            static_cast<float>(z_min),
            static_cast<float>(dx),
            static_cast<float>(dy),
            static_cast<float>(dz),
            static_cast<float>(min_depth)
        );
    });

    return grad_feats;
}

} // namespace omnivox
