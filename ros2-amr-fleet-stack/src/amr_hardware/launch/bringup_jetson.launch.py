from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    slam = LaunchConfiguration("slam")
    mcu_device = LaunchConfiguration("mcu_device")
    mcu_baud = LaunchConfiguration("mcu_baud")

    pkg_desc = FindPackageShare("amr_description")
    pkg_hw = FindPackageShare("amr_hardware")
    pkg_loc = FindPackageShare("amr_localization")
    pkg_nav = FindPackageShare("amr_navigation")

    rplidar_cfg = PathJoinSubstitution([pkg_hw, "config", "rplidar_s2.yaml"])
    imu_cfg = PathJoinSubstitution([pkg_hw, "config", "imu_filter.yaml"])

    # micro-ROS Agent bridging STM32 / ESP32 serial MCU into ROS 2 DDS
    microros_agent = Node(
        package="micro_ros_agent",
        executable="micro_ros_agent",
        name="micro_ros_agent",
        arguments=["serial", "--dev", mcu_device, "-b", mcu_baud],
        output="screen",
    )

    robot_stack = GroupAction(
        [
            PushRosNamespace(robot_name),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_desc, "launch", "description.launch.py"])
                ),
                launch_arguments={
                    "robot_name": robot_name,
                    "use_sim_time": "false",
                    "use_gazebo": "false",
                }.items(),
            ),
            Node(
                package="rplidar_ros",
                executable="rplidar_node",
                name="rplidar_node",
                parameters=[rplidar_cfg],
                output="screen",
            ),
            Node(
                package="imu_filter_madgwick",
                executable="imu_filter_madgwick_node",
                name="imu_filter_node",
                parameters=[imu_cfg],
                remappings=[
                    ("imu/data_raw", "imu/data_raw"),
                    ("imu/data", "imu/data"),
                ],
                output="screen",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "ekf.launch.py"])
                ),
                launch_arguments={"use_sim_time": "false"}.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "slam.launch.py"])
                ),
                launch_arguments={"use_sim_time": "false"}.items(),
                condition=IfCondition(slam),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "localization.launch.py"])
                ),
                launch_arguments={"use_sim_time": "false"}.items(),
                condition=UnlessCondition(slam),
            ),
            TimerAction(
                period=4.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution([pkg_nav, "launch", "nav2_bringup.launch.py"])
                        ),
                        launch_arguments={
                            "robot_name": robot_name,
                            "use_sim_time": "false",
                        }.items(),
                    )
                ],
            ),
            Node(
                package="amr_hardware",
                executable="hardware_health_node",
                name="hardware_health_node",
                output="screen",
            ),
        ]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="amr_01"),
            DeclareLaunchArgument("slam", default_value="false"),
            DeclareLaunchArgument("mcu_device", default_value="/dev/microros_mcu"),
            DeclareLaunchArgument("mcu_baud", default_value="921600"),
            microros_agent,
            robot_stack,
        ]
    )
