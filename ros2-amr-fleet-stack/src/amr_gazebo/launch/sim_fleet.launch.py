from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def _build_amr_stack(robot_name: str, x: float, y: float, yaw: float):
    pkg_desc = FindPackageShare("amr_description")
    pkg_loc = FindPackageShare("amr_localization")
    pkg_nav = FindPackageShare("amr_navigation")

    return GroupAction(
        [
            PushRosNamespace(robot_name),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_desc, "launch", "description.launch.py"])
                ),
                launch_arguments={
                    "robot_name": robot_name,
                    "use_sim_time": "true",
                    "use_gazebo": "true",
                }.items(),
            ),
            Node(
                package="ros_gz_sim",
                executable="create",
                name=f"spawn_{robot_name}",
                arguments=[
                    "-name",
                    robot_name,
                    "-topic",
                    "robot_description",
                    "-x",
                    str(x),
                    "-y",
                    str(y),
                    "-z",
                    "0.05",
                    "-Y",
                    str(yaw),
                ],
                output="screen",
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name=f"{robot_name}_gz_bridge",
                arguments=[
                    f"/model/{robot_name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                    f"/model/{robot_name}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                    f"/model/{robot_name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                    f"/model/{robot_name}/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                    f"/model/{robot_name}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
                ],
                remappings=[
                    (f"/model/{robot_name}/cmd_vel", "cmd_vel"),
                    (f"/model/{robot_name}/odometry", "wheel/odom"),
                    (f"/model/{robot_name}/scan", "scan"),
                    (f"/model/{robot_name}/imu", "imu/data"),
                    (f"/model/{robot_name}/joint_states", "joint_states"),
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "ekf.launch.py"])
                ),
                launch_arguments={"use_sim_time": "true"}.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "localization.launch.py"])
                ),
                launch_arguments={
                    "use_sim_time": "true",
                    "use_shared_map": "true",
                    "initial_x": str(x),
                    "initial_y": str(y),
                    "initial_yaw": str(yaw),
                }.items(),
            ),
            TimerAction(
                period=5.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution([pkg_nav, "launch", "nav2_bringup.launch.py"])
                        ),
                        launch_arguments={
                            "robot_name": robot_name,
                            "use_sim_time": "true",
                        }.items(),
                    )
                ],
            ),
        ]
    )


def generate_launch_description():
    headless = LaunchConfiguration("headless")
    use_rviz = LaunchConfiguration("use_rviz")

    pkg_gazebo = FindPackageShare("amr_gazebo")
    pkg_desc = FindPackageShare("amr_description")
    pkg_nav = FindPackageShare("amr_navigation")
    pkg_fleet = FindPackageShare("amr_fleet")

    world_file = PathJoinSubstitution([pkg_gazebo, "worlds", "warehouse.sdf"])
    bridge_config = PathJoinSubstitution([pkg_gazebo, "config", "gz_bridge.yaml"])
    map_yaml = PathJoinSubstitution([pkg_nav, "maps", "warehouse_map.yaml"])
    rviz_config = PathJoinSubstitution([pkg_desc, "rviz", "fleet_nav.rviz"])

    gz_sim_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": ["-r ", world_file]}.items(),
        condition=UnlessCondition(headless),
    )

    gz_sim_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": ["-r -s ", world_file]}.items(),
        condition=IfCondition(headless),
    )

    global_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="global_gz_bridge",
        parameters=[{"config_file": bridge_config}],
        output="screen",
    )

    dynamic_obstacles = Node(
        package="amr_gazebo",
        executable="dynamic_obstacles_node.py",
        name="dynamic_obstacles_node",
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    shared_map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="shared_map_server",
        parameters=[{"yaml_filename": map_yaml, "use_sim_time": True}],
        output="screen",
    )

    shared_map_lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_shared_map",
        parameters=[
            {
                "use_sim_time": True,
                "autostart": True,
                "node_names": ["shared_map_server"],
            }
        ],
        output="screen",
    )

    fleet_manager = TimerAction(
        period=8.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_fleet, "launch", "fleet_manager.launch.py"])
                ),
                launch_arguments={"use_sim_time": "true"}.items(),
            )
        ],
    )

    wms_dashboard = Node(
        package="amr_wms",
        executable="wms_server",
        name="wms_server_node",
        arguments=["--host", "0.0.0.0", "--port", "8080"],
        output="screen",
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz),
        output="screen",
    )

    virtual_fleet_spawns = [
        _build_amr_stack("amr_01", -7.5, -2.5, 0.0),
        _build_amr_stack("amr_02", -7.5, 2.5, 0.0),
        _build_amr_stack("amr_03", -7.5, 0.0, 0.0),
        _build_amr_stack("amr_04", -5.5, -4.5, 0.0),
        _build_amr_stack("amr_05", -5.5, 4.5, 0.0),
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            gz_sim_gui,
            gz_sim_headless,
            global_bridge,
            dynamic_obstacles,
            shared_map_server,
            shared_map_lifecycle,
            *virtual_fleet_spawns,
            fleet_manager,
            wms_dashboard,
            rviz_node,
        ]
    )
