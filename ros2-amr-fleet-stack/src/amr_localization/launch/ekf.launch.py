from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    ekf_config = PathJoinSubstitution([FindPackageShare("amr_localization"), "config", "ekf.yaml"])

    lidar_odom_node = Node(
        package="amr_localization",
        executable="lidar_odometry_node",
        name="lidar_odometry_node",
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        parameters=[ekf_config, {"use_sim_time": use_sim_time}],
        remappings=[
            ("/tf", "tf"),
            ("/tf_static", "tf_static"),
        ],
        output="screen",
    )

    ekf_monitor_node = Node(
        package="amr_localization",
        executable="ekf_monitor_node",
        name="ekf_monitor_node",
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            lidar_odom_node,
            ekf_node,
            ekf_monitor_node,
        ]
    )
