cmake_minimum_required(VERSION 3.20)
project(locomotion_500hz VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Dense
    PATHS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
    REQUIRED
  )
else()
  get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
endif()

add_compile_options(
  -Wall
  -Wextra
  -Wpedantic
  -Werror
  $<$<CONFIG:Release>:-O3>
)

set(LOCOMOTION_SOURCES
  src/nn_layers.cpp
  src/rma_encoder.cpp
  src/terrain_estimator.cpp
  src/hil_thermal_guard.cpp
  src/controller.cpp
  src/c_api.cpp
)

add_library(locomotion_500hz SHARED ${LOCOMOTION_SOURCES})
target_include_directories(locomotion_500hz PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
)

add_library(locomotion_500hz_static STATIC ${LOCOMOTION_SOURCES})
target_include_directories(locomotion_500hz_static PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${EIGEN3_INCLUDE_DIR}
)

add_executable(benchmark_500hz src/main_benchmark.cpp)
target_link_libraries(benchmark_500hz PRIVATE locomotion_500hz_static)

add_executable(test_controller tests/test_controller.cpp)
target_link_libraries(test_controller PRIVATE locomotion_500hz_static)

enable_testing()
add_test(NAME LocomotionControllerTests COMMAND test_controller)
