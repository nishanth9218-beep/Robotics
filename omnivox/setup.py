import os
from setuptools import find_packages, setup

ext_modules = []
cmdclass = {}

try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    if CUDA_HOME is not None and torch.cuda.is_available():
        ext_modules.append(
            CUDAExtension(
                name="omnivox_cuda",
                sources=[
                    "csrc/voxel_proj_ops.cpp",
                    "csrc/voxel_proj_kernel.cu",
                ],
                extra_compile_args={
                    "cxx": ["-O3"],
                    "nvcc": [
                        "-O3",
                        "--use_fast_math",
                        # Include Jetson AGX Orin (sm_87) + Ampere/Ada desktop GPUs
                        "-gencode=arch=compute_80,code=sm_80",
                        "-gencode=arch=compute_86,code=sm_86",
                        "-gencode=arch=compute_87,code=sm_87",
                        "-gencode=arch=compute_89,code=sm_89",
                    ],
                },
            )
        )
        cmdclass["build_ext"] = BuildExtension
except ImportError:
    pass

setup(
    name="omnivox",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
