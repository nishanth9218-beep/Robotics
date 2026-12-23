from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    config_file = PathJoinSubstitution(
        [FindPackageShare("tactile_assembly_ros2"), "config", "usbc_impedance.yaml"]
    )
    weights_arg = DeclareLaunchArgument(
        "residual_weights_path",
        default_value="",
        description="Path to exported C++ residual policy weights (.bin or .json)",
    )

    node = Node(
        package="tactile_assembly_ros2",
        executable="assembly_cell_node",
        name="assembly_cell_node",
        output="screen",
        parameters=[
            config_file,
            {"residual_weights_path": LaunchConfiguration("residual_weights_path")},
        ],
    )
    return LaunchDescription([weights_arg, node])
