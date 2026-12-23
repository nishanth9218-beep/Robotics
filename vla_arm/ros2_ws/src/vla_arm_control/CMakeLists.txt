cmake_minimum_required(VERSION 3.16)
project(vla_arm_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

option(WITH_MOVEIT2 "Enable MoveIt 2 MoveGroupInterface Cartesian fallback" ON)
if(WITH_MOVEIT2)
  find_package(moveit_ros_planning_interface QUIET)
endif()

add_executable(vla_cartesian_bridge src/vla_cartesian_bridge.cpp)
target_compile_features(vla_cartesian_bridge PUBLIC cxx_std_20)
target_include_directories(vla_cartesian_bridge PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${EIGEN3_INCLUDE_DIRS}
)
ament_target_dependencies(vla_cartesian_bridge
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
  trajectory_msgs
  control_msgs
)

if(WITH_MOVEIT2 AND moveit_ros_planning_interface_FOUND)
  target_compile_definitions(vla_cartesian_bridge PRIVATE HAVE_MOVEIT2=1)
  ament_target_dependencies(vla_cartesian_bridge moveit_ros_planning_interface)
endif()

install(TARGETS vla_cartesian_bridge DESTINATION lib/${PROJECT_NAME})
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS vla_arm_control/vla_ros_node.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
