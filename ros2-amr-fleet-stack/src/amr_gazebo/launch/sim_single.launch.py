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


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    slam = LaunchConfiguration("slam")
    headless = LaunchConfiguration("headless")
    use_rviz = LaunchConfiguration("use_rviz")

    pkg_gazebo = FindPackageShare("amr_gazebo")
    pkg_desc = FindPackageShare("amr_description")
    pkg_loc = FindPackageShare("amr_localization")
    pkg_nav = FindPackageShare("amr_navigation")

    world_file = PathJoinSubstitution([pkg_gazebo, "worlds", "warehouse.sdf"])
    bridge_config = PathJoinSubstitution([pkg_gazebo, "config", "gz_bridge.yaml"])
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

    robot_group = GroupAction(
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
                name="spawn_amr",
                arguments=[
                    "-name",
                    robot_name,
                    "-topic",
                    "robot_description",
                    "-x",
                    "-7.5",
                    "-y",
                    "-2.5",
                    "-z",
                    "0.05",
                ],
                output="screen",
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="amr_gz_bridge",
                arguments=[
                    ["/model/", robot_name, "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist"],
                    ["/model/", robot_name, "/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry"],
                    ["/model/", robot_name, "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"],
                    ["/model/", robot_name, "/imu@sensor_msgs/msg/Imu[gz.msgs.IMU"],
                    ["/model/", robot_name, "/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model"],
                ],
                remappings=[
                    (["/model/", robot_name, "/cmd_vel"], "cmd_vel"),
                    (["/model/", robot_name, "/odometry"], "wheel/odom"),
                    (["/model/", robot_name, "/scan"], "scan"),
                    (["/model/", robot_name, "/imu"], "imu/data"),
                    (["/model/", robot_name, "/joint_states"], "joint_states"),
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
            # EKF + LiDAR Odometry Fusion
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "ekf.launch.py"])
                ),
                launch_arguments={"use_sim_time": "true"}.items(),
            ),
            # SLAM Toolbox (mapping mode)
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "slam.launch.py"])
                ),
                launch_arguments={"use_sim_time": "true"}.items(),
                condition=IfCondition(slam),
            ),
            # AMCL + Map Server (localization mode)
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([pkg_loc, "launch", "localization.launch.py"])
                ),
                launch_arguments={
                    "use_sim_time": "true",
                    "initial_x": "-7.5",
                    "initial_y": "-2.5",
                    "initial_yaw": "0.0",
                }.items(),
                condition=UnlessCondition(slam),
            ),
            # Nav2 delayed slightly to let EKF/TF settle
            TimerAction(
                period=4.0,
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

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz),
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="amr_01"),
            DeclareLaunchArgument("slam", default_value="true"),
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            gz_sim_gui,
            gz_sim_headless,
            global_bridge,
            dynamic_obstacles,
            robot_group,
            rviz_node,
        ]
    )
