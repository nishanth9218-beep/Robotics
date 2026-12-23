from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    use_sim_time = LaunchConfiguration("use_sim_time")
    use_gazebo = LaunchConfiguration("use_gazebo")
    use_ros2_control = LaunchConfiguration("use_ros2_control")
    ros2_control_plugin = LaunchConfiguration("ros2_control_plugin")

    xacro_file = PathJoinSubstitution(
        [FindPackageShare("amr_description"), "urdf", "amr_rover.urdf.xacro"]
    )

    robot_description = ParameterValue(
        Command(
            [
                FindExecutable(name="xacro"),
                " ",
                xacro_file,
                " robot_name:=",
                robot_name,
                " use_gazebo:=",
                use_gazebo,
                " use_ros2_control:=",
                use_ros2_control,
                " ros2_control_plugin:=",
                ros2_control_plugin,
            ]
        ),
        value_type=str,
    )

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            {
                "robot_description": robot_description,
                "use_sim_time": use_sim_time,
            }
        ],
        remappings=[
            ("/tf", "tf"),
            ("/tf_static", "tf_static"),
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_name", default_value="amr_01"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("use_gazebo", default_value="true"),
            DeclareLaunchArgument("use_ros2_control", default_value="false"),
            DeclareLaunchArgument("ros2_control_plugin", default_value="mock_components/GenericSystem"),
            rsp_node,
        ]
    )
