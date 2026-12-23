from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    use_shared_map = LaunchConfiguration("use_shared_map")
    initial_x = LaunchConfiguration("initial_x")
    initial_y = LaunchConfiguration("initial_y")
    initial_yaw = LaunchConfiguration("initial_yaw")

    amcl_config = PathJoinSubstitution([FindPackageShare("amr_localization"), "config", "amcl.yaml"])
    map_yaml = PathJoinSubstitution([FindPackageShare("amr_navigation"), "maps", "warehouse_map.yaml"])

    map_server_node = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        parameters=[{"yaml_filename": map_yaml, "use_sim_time": use_sim_time}],
        remappings=[("/map", "/map")],
        condition=UnlessCondition(use_shared_map),
        output="screen",
    )

    amcl_node = Node(
        package="nav2_amcl",
        executable="amcl",
        name="amcl",
        parameters=[
            amcl_config,
            {
                "use_sim_time": use_sim_time,
                "initial_pose.x": initial_x,
                "initial_pose.y": initial_y,
                "initial_pose.yaw": initial_yaw,
            },
        ],
        remappings=[
            ("/tf", "tf"),
            ("/tf_static", "tf_static"),
            ("map", "/map"),
        ],
        output="screen",
    )

    lifecycle_shared = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_localization",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": ["amcl"],
            }
        ],
        condition=IfCondition(use_shared_map),
        output="screen",
    )

    lifecycle_standalone = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_localization_standalone",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": ["map_server", "amcl"],
            }
        ],
        condition=UnlessCondition(use_shared_map),
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("use_shared_map", default_value="false"),
            DeclareLaunchArgument("initial_x", default_value="0.0"),
            DeclareLaunchArgument("initial_y", default_value="0.0"),
            DeclareLaunchArgument("initial_yaw", default_value="0.0"),
            map_server_node,
            amcl_node,
            lifecycle_shared,
            lifecycle_standalone,
        ]
    )
