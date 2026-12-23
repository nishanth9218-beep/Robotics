cmake_minimum_required(VERSION 3.20)
project(tactile_assembly_ros2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

set(CORE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../cpp")

add_library(tactile_rt_core_ros2 STATIC
  ${CORE_ROOT}/src/impedance_controller.cpp
  ${CORE_ROOT}/src/residual_policy.cpp
  ${CORE_ROOT}/src/rt_loop.cpp
  ${CORE_ROOT}/src/insertion_pipeline.cpp
)
set_target_properties(tactile_rt_core_ros2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tactile_rt_core_ros2 PUBLIC ${CORE_ROOT}/include)
target_link_libraries(tactile_rt_core_ros2 PUBLIC Eigen3::Eigen)

# 1. ros2_control ControllerInterface plugin shared library
add_library(${PROJECT_NAME} SHARED
  src/tactile_assembly_controller.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME} tactile_rt_core_ros2)
ament_target_dependencies(${PROJECT_NAME}
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
)
pluginlib_export_plugin_description_file(controller_interface tactile_assembly_plugins.xml)

# 2. Standalone RT node
add_executable(assembly_cell_node src/assembly_cell_node.cpp)
target_link_libraries(assembly_cell_node tactile_rt_core_ros2)
ament_target_dependencies(assembly_cell_node rclcpp geometry_msgs sensor_msgs std_msgs)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS assembly_cell_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(FILES tactile_assembly_plugins.xml DESTINATION share/${PROJECT_NAME})

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_dependencies(controller_interface hardware_interface pluginlib rclcpp rclcpp_lifecycle)
ament_package()
