cmake_minimum_required(VERSION 3.18)
project(omnivox_trt_plugin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# Default SM 87 = Jetson AGX Orin; override with -DCMAKE_CUDA_ARCHITECTURES=86;87;89
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 87)
endif()

find_package(CUDAToolkit REQUIRED)
find_library(NVINFER_LIB nvinfer REQUIRED)

add_library(omnivox_trt SHARED
  VoxelProjPlugin.cpp
)

target_include_directories(omnivox_trt PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(omnivox_trt PRIVATE
  ${NVINFER_LIB}
  CUDA::cudart
)
