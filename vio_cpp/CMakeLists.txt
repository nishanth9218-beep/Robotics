cmake_minimum_required(VERSION 3.20)
project(vio_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video)
if(OpenCV_VERSION_MAJOR GREATER_EQUAL 5)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video geometry calib features)
else()
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video calib3d)
endif()
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)

add_library(vio_core STATIC
  src/imu/preintegrator.cpp
  src/vision/feature_tracker.cpp
  src/backend/marginalization.cpp
  src/backend/sliding_window_vio.cpp
  src/pipeline/vio_pipeline.cpp
  src/io/dataset_loader.cpp
)

target_include_directories(vio_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(vio_core
  PUBLIC
    Eigen3::Eigen
    Ceres::ceres
    ${OpenCV_LIBS}
    Threads::Threads
)

target_compile_options(vio_core PRIVATE
  -Wall -Wextra -Wpedantic
  $<$<CONFIG:Release>:-O3 -DNDEBUG>
)

# Check if compiler supports -mcpu=native on ARM64 macOS or -march=native on x86_64
include(CheckCXXCompilerFlag)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
  if(HAS_MCPU_NATIVE)
    target_compile_options(vio_core PRIVATE $<$<CONFIG:Release>:-mcpu=native>)
  endif()
else()
  check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    target_compile_options(vio_core PRIVATE $<$<CONFIG:Release>:-march=native>)
  endif()
endif()

add_executable(vio_runner apps/vio_runner.cpp)
target_link_libraries(vio_runner PRIVATE vio_core)
target_compile_options(vio_runner PRIVATE $<$<CONFIG:Release>:-O3 -DNDEBUG>)

enable_testing()

function(add_vio_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE vio_core)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_vio_test(test_spsc_queue tests/test_spsc_queue.cpp)
add_vio_test(test_lie_and_preintegration tests/test_lie_and_preintegration.cpp)
add_vio_test(test_ceres_factors tests/test_ceres_factors.cpp)
add_vio_test(test_pipeline_e2e tests/test_pipeline_e2e.cpp)
