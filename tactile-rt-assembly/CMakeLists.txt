cmake_minimum_required(VERSION 3.20)
project(tactile_rt_assembly VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TACTILE_RT_BUILD_TESTS "Build C++ unit and real-time tests" ON)
option(TACTILE_RT_ENABLE_NATIVE_OPT "Enable -march=native on release builds" OFF)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

add_library(tactile_rt_core STATIC
    cpp/src/impedance_controller.cpp
    cpp/src/residual_policy.cpp
    cpp/src/rt_loop.cpp
    cpp/src/insertion_pipeline.cpp
)

target_include_directories(tactile_rt_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(tactile_rt_core
    PUBLIC
        Eigen3::Eigen
        Threads::Threads
)

target_compile_options(tactile_rt_core PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

if(TACTILE_RT_ENABLE_NATIVE_OPT)
    target_compile_options(tactile_rt_core PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(tactile_rt_core PUBLIC rt)
endif()

# Shared C-ABI library for Python / MuJoCo closed-loop verification
add_library(tactile_rt_c SHARED
    cpp/src/c_api.cpp
)
target_link_libraries(tactile_rt_c PRIVATE tactile_rt_core)
target_compile_options(tactile_rt_c PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
set_target_properties(tactile_rt_c PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# Real-time 1 kHz assembly cell binary
add_executable(tactile_rt_cell
    cpp/src/main_cell.cpp
)
target_link_libraries(tactile_rt_cell PRIVATE tactile_rt_core)
target_compile_options(tactile_rt_cell PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)

if(TACTILE_RT_BUILD_TESTS)
    enable_testing()
    add_executable(tactile_rt_tests
        cpp/tests/test_impedance_and_rt.cpp
    )
    target_link_libraries(tactile_rt_tests PRIVATE tactile_rt_core)
    target_compile_options(tactile_rt_tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME tactile_rt_unit_tests COMMAND tactile_rt_tests)
endif()
