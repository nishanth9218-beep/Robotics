from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    robot_ids = LaunchConfiguration("robot_ids")

    fleet_manager = Node(
        package="amr_fleet",
        executable="fleet_manager_node",
        name="fleet_manager_node",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "robot_ids": robot_ids,
            }
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "robot_ids",
                default_value="['amr_01', 'amr_02', 'amr_03', 'amr_04', 'amr_05', 'amr_jetson']",
            ),
            fleet_manager,
        ]
    )
