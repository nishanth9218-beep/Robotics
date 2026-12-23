from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    lean = LaunchConfiguration("lean")

    pkg_nav = FindPackageShare("amr_navigation")
    params_mppi = PathJoinSubstitution([pkg_nav, "config", "nav2_params.yaml"])
    params_lean = PathJoinSubstitution([pkg_nav, "config", "nav2_params_lean.yaml"])
    twist_mux_cfg = PathJoinSubstitution([pkg_nav, "config", "twist_mux.yaml"])

    configured_mppi = RewrittenYaml(
        source_file=params_mppi,
        root_key="",
        param_rewrites={"use_sim_time": use_sim_time},
        convert_types=True,
    )
    configured_lean = RewrittenYaml(
        source_file=params_lean,
        root_key="",
        param_rewrites={"use_sim_time": use_sim_time},
        convert_types=True,
    )

    remappings = [
        ("/tf", "tf"),
        ("/tf_static", "tf_static"),
        ("/map", "/map"),
    ]

    lifecycle_nodes = [
        "controller_server",
        "planner_server",
        "behavior_server",
        "bt_navigator",
        "velocity_smoother",
        "collision_monitor",
    ]

    def make_nav2_nodes(cfg, cond):
        return [
            Node(
                package="nav2_controller",
                executable="controller_server",
                output="screen",
                parameters=[cfg],
                remappings=remappings + [("cmd_vel", "cmd_vel_nav")],
                condition=cond,
            ),
            Node(
                package="nav2_planner",
                executable="planner_server",
                name="planner_server",
                output="screen",
                parameters=[cfg],
                remappings=remappings,
                condition=cond,
            ),
            Node(
                package="nav2_behaviors",
                executable="behavior_server",
                name="behavior_server",
                output="screen",
                parameters=[cfg],
                remappings=remappings,
                condition=cond,
            ),
            Node(
                package="nav2_bt_navigator",
                executable="bt_navigator",
                name="bt_navigator",
                output="screen",
                parameters=[cfg],
                remappings=remappings,
                condition=cond,
            ),
            Node(
                package="nav2_velocity_smoother",
                executable="velocity_smoother",
                name="velocity_smoother",
                output="screen",
                parameters=[cfg],
                remappings=remappings + [
                    ("cmd_vel", "cmd_vel_nav"),
                    ("cmd_vel_smoothed", "cmd_vel_smoothed"),
                ],
                condition=cond,
            ),
            Node(
                package="nav2_collision_monitor",
                executable="collision_monitor",
                name="collision_monitor",
                output="screen",
                parameters=[cfg],
                remappings=remappings,
                condition=cond,
            ),
        ]

    twist_mux_node = Node(
        package="twist_mux",
        executable="twist_mux",
        name="twist_mux",
        output="screen",
        parameters=[twist_mux_cfg, {"use_sim_time": use_sim_time}],
        remappings=[("cmd_vel_out", "cmd_vel_muxed")],
    )

    lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "autostart": autostart,
                "node_names": lifecycle_nodes,
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="amr_01"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("autostart", default_value="true"),
            DeclareLaunchArgument("lean", default_value="false"),
            *make_nav2_nodes(configured_mppi, UnlessCondition(lean)),
            *make_nav2_nodes(configured_lean, IfCondition(lean)),
            twist_mux_node,
            lifecycle_manager,
        ]
    )
