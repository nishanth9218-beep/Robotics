from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Hardware-agnostic rover bringup supporting ros2_control, generic serial, or micro-ROS."""
    robot_name = LaunchConfiguration("robot_name")
    hardware_driver = LaunchConfiguration("hardware_driver")  # ros2_control_mock | generic_serial | microros
    ros2_control_plugin = LaunchConfiguration("ros2_control_plugin")
    slam = LaunchConfiguration("slam")
    lean = LaunchConfiguration("lean")
    serial_port = LaunchConfiguration("serial_port")
    baud_rate = LaunchConfiguration("baud_rate")

    pkg_desc = FindPackageShare("amr_description")
    pkg_hw = FindPackageShare("amr_hardware")
    pkg_loc = FindPackageShare("amr_localization")
    pkg_nav = FindPackageShare("amr_navigation")

    controllers_yaml = PathJoinSubstitution([pkg_hw, "config", "ros2_control_controllers.yaml"])
    rplidar_cfg = PathJoinSubstitution([pkg_hw, "config", "rplidar_s2.yaml"])
    imu_cfg = PathJoinSubstitution([pkg_hw, "config", "imu_filter.yaml"])

    use_ros2_control = PythonExpression(
        ["'", hardware_driver, "' in ['ros2_control_mock', 'ros2_control_cpp']"]
    )
    use_mock_sensors = PythonExpression(["'", hardware_driver, "' == 'ros2_control_mock'"])
    use_generic_serial = PythonExpression(["'", hardware_driver, "' == 'generic_serial'"])
    use_microros = PythonExpression(["'", hardware_driver, "' == 'microros'"])

    microros_agent = Node(
        package="micro_ros_agent",
        executable="micro_ros_agent",
        name="micro_ros_agent",
        arguments=["serial", "--dev", serial_port, "-b", baud_rate],
        condition=IfCondition(use_microros),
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
                    "use_ros2_control": use_ros2_control,
                    "ros2_control_plugin": ros2_control_plugin,
                }.items(),
            ),
            # Option A: Universal ros2_control manager + DiffDriveController ("USB plug")
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                parameters=[controllers_yaml],
                remappings=[
                    ("/tf", "tf"),
                    ("/tf_static", "tf_static"),
                    ("diff_drive_controller/odom", "wheel/odom"),
                ],
                condition=IfCondition(use_ros2_control),
                output="screen",
            ),
            Node(
                package="twist_stamper",
                executable="twist_stamper",
                name="cmd_vel_stamper",
                remappings=[
                    ("cmd_vel_in", "cmd_vel"),
                    ("cmd_vel_out", "diff_drive_controller/cmd_vel"),
                ],
                condition=IfCondition(use_ros2_control),
                output="screen",
            ),
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=["joint_state_broadcaster", "--controller-manager", "controller_manager"],
                condition=IfCondition(use_ros2_control),
                output="screen",
            ),
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=["diff_drive_controller", "--controller-manager", "controller_manager"],
                condition=IfCondition(use_ros2_control),
                output="screen",
            ),
            # Option B: Generic serial USB-UART bridge for Arduino / Pico / ESP32 / STM32
            Node(
                package="amr_hardware",
                executable="generic_serial_bridge_node",
                name="generic_serial_bridge_node",
                parameters=[{"serial_port": serial_port, "baud_rate": baud_rate}],
                condition=IfCondition(use_generic_serial),
                output="screen",
            ),
            # LiDAR + IMU filter on physical hardware, OR synthetic sensors in mock dry-run
            Node(
                package="rplidar_ros",
                executable="rplidar_node",
                name="rplidar_node",
                parameters=[rplidar_cfg],
                condition=UnlessCondition(use_mock_sensors),
                output="screen",
            ),
            Node(
                package="imu_filter_madgwick",
                executable="imu_filter_madgwick_node",
                name="imu_filter_node",
                parameters=[imu_cfg],
                condition=UnlessCondition(use_mock_sensors),
                output="screen",
            ),
            Node(
                package="amr_hardware",
                executable="mock_sensors_node",
                name="mock_sensors_node",
                condition=IfCondition(use_mock_sensors),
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
                            "lean": lean,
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
            DeclareLaunchArgument(
                "hardware_driver",
                default_value="ros2_control_cpp",
                description="One of: ros2_control_cpp, ros2_control_mock, generic_serial, microros",
            ),
            DeclareLaunchArgument(
                "ros2_control_plugin",
                default_value="amr_hardware_cpp/DiffDriveSystemHardware",
            ),
            DeclareLaunchArgument("slam", default_value="false"),
            DeclareLaunchArgument("lean", default_value="true"),
            DeclareLaunchArgument("serial_port", default_value="/dev/ttyUSB0"),
            DeclareLaunchArgument("baud_rate", default_value="115200"),
            microros_agent,
            robot_stack,
        ]
    )
