#!/usr/bin/env python3
"""ROS 2 Fleet Manager Node orchestrating multi-AMR Nav2 NavigateToPose missions."""

import json
import math
from pathlib import Path
import yaml

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray

from amr_fleet.fleet_core import ConflictZone, FleetCoordinator, StationPose


def _yaw_from_quat(z: float, w: float) -> float:
    return 2.0 * math.atan2(z, w)


class FleetManagerNode(Node):
    """Coordinates warehouse tasks, NavigateToPose actions, and zone yielding."""

    def __init__(self) -> None:
        super().__init__("fleet_manager_node")
        default_graph = str(
            Path(get_package_share_directory("amr_fleet")) / "config" / "warehouse_graph.yaml"
        )
        self.declare_parameter("graph_file", default_graph)
        self.declare_parameter(
            "robot_ids", ["amr_01", "amr_02", "amr_03", "amr_04", "amr_05", "amr_jetson"]
        )

        graph_path = Path(str(self.get_parameter("graph_file").value))
        graph_data = yaml.safe_load(graph_path.read_text())

        stations = {
            name: StationPose(name=name, x=float(v["x"]), y=float(v["y"]), yaw=float(v.get("yaw", 0.0)))
            for name, v in graph_data.get("stations", {}).items()
        }
        zones = {
            name: ConflictZone(
                name=name,
                min_x=float(v["min_x"]),
                max_x=float(v["max_x"]),
                min_y=float(v["min_y"]),
                max_y=float(v["max_y"]),
            )
            for name, v in graph_data.get("conflict_zones", {}).items()
        }

        self.coordinator = FleetCoordinator(stations=stations, conflict_zones=zones)
        self.robot_ids = list(self.get_parameter("robot_ids").value)
        self.nav_clients: dict[str, ActionClient] = {}
        self.goal_handles: dict[str, object] = {}
        self.yield_pubs: dict[str, object] = {}
        self.dock_pubs: dict[str, object] = {}
        self.battery_levels: dict[str, float] = {rid: 100.0 for rid in self.robot_ids}

        for rid in self.robot_ids:
            self.coordinator.register_robot(rid)
            self.nav_clients[rid] = ActionClient(self, NavigateToPose, f"/{rid}/navigate_to_pose")
            # Publish yield holds onto dedicated twist_mux input so we never fight Nav2 on cmd_vel
            self.yield_pubs[rid] = self.create_publisher(Twist, f"/{rid}/fleet_yield_cmd", 10)
            self.dock_pubs[rid] = self.create_publisher(Bool, f"/{rid}/dock_enable", 10)
            self.create_subscription(
                PoseWithCovarianceStamped,
                f"/{rid}/amcl_pose",
                lambda msg, robot_id=rid: self._on_amcl_pose(robot_id, msg),
                10,
            )
            self.create_subscription(
                Odometry,
                f"/{rid}/odometry/filtered",
                lambda msg, robot_id=rid: self._on_odom_fallback(robot_id, msg),
                10,
            )

        self.amcl_seen: set[str] = set()
        self.create_subscription(String, "/fleet/task_request", self._on_task_request, 10)
        self.create_subscription(String, "/fleet/battery_override", self._on_battery_override, 10)
        self.pub_status = self.create_publisher(String, "/fleet/status", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/fleet/markers", 10)

        self.create_timer(0.5, self._on_control_loop)
        self.create_timer(1.0, self._publish_telemetry)
        self.get_logger().info(f"FleetManagerNode ready for robots: {self.robot_ids}")

    def _on_amcl_pose(self, robot_id: str, msg: PoseWithCovarianceStamped) -> None:
        self.amcl_seen.add(robot_id)
        p = msg.pose.pose
        self.coordinator.update_robot_pose(
            robot_id,
            p.position.x,
            p.position.y,
            _yaw_from_quat(p.orientation.z, p.orientation.w),
            battery_pct=self.battery_levels.get(robot_id, 100.0),
        )

    def _on_odom_fallback(self, robot_id: str, msg: Odometry) -> None:
        if robot_id in self.amcl_seen:
            return
        p = msg.pose.pose
        self.coordinator.update_robot_pose(
            robot_id,
            p.position.x,
            p.position.y,
            _yaw_from_quat(p.orientation.z, p.orientation.w),
            battery_pct=self.battery_levels.get(robot_id, 100.0),
        )

    def _on_battery_override(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            rid = str(data["robot_id"])
            pct = float(data["battery_pct"])
            self.battery_levels[rid] = pct
            if rid in self.coordinator.robots:
                r = self.coordinator.robots[rid]
                self.coordinator.update_robot_pose(rid, r.x, r.y, r.yaw, battery_pct=pct)
        except Exception as exc:
            self.get_logger().error(f"Invalid battery override '{msg.data}': {exc}")

    def _on_task_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            task = self.coordinator.submit_task(
                pickup_station=req["pickup"],
                dropoff_station=req["dropoff"],
                priority=int(req.get("priority", 1)),
            )
            self.get_logger().info(
                f"Queued {task.task_id}: {task.pickup_station} -> {task.dropoff_station}"
            )
        except Exception as exc:
            self.get_logger().error(f"Invalid task request '{msg.data}': {exc}")

    def _send_nav_goal(self, robot_id: str, station: StationPose) -> None:
        client = self.nav_clients[robot_id]
        if not client.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn(f"Nav2 action server unavailable for {robot_id}; retrying...")
            return

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = station.x
        goal.pose.pose.position.y = station.y
        goal.pose.pose.orientation.z = math.sin(station.yaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(station.yaw * 0.5)

        self.get_logger().info(
            f"Dispatching {robot_id} -> {station.name} ({station.x:.2f}, {station.y:.2f})"
        )
        fut = client.send_goal_async(goal)
        fut.add_done_callback(lambda f, rid=robot_id: self._on_goal_response(rid, f))

    def _on_goal_response(self, robot_id: str, future) -> None:
        handle = future.result()
        if not handle or not handle.accepted:
            self.get_logger().warn(f"Goal rejected for {robot_id}")
            self.coordinator.mark_task_failed(robot_id)
            return
        self.goal_handles[robot_id] = handle
        res_fut = handle.get_result_async()
        res_fut.add_done_callback(lambda f, rid=robot_id: self._on_goal_result(rid, f))

    def _on_goal_result(self, robot_id: str, future) -> None:
        self.goal_handles.pop(robot_id, None)
        was_charging = (
            robot_id in self.coordinator.robots
            and self.coordinator.robots[robot_id].status == "EN_ROUTE_CHARGE"
        )
        next_station = self.coordinator.mark_leg_completed(robot_id)
        if next_station is not None:
            self._send_nav_goal(robot_id, next_station)
        elif was_charging:
            dock_msg = Bool()
            dock_msg.data = True
            self.dock_pubs[robot_id].publish(dock_msg)
            self.get_logger().info(f"{robot_id} reached dock -> triggered AprilTag <5mm visual servoing.")
        else:
            self.get_logger().info(f"{robot_id} completed mission and is now IDLE.")

    def _on_control_loop(self) -> None:
        for robot_id, task, station in self.coordinator.assign_pending_tasks():
            self._send_nav_goal(robot_id, station)

        for robot_id in self.robot_ids:
            must_yield, reason = self.coordinator.should_yield(robot_id)
            if must_yield:
                # Publish zero twist momentarily while Nav2 MPPI re-evaluates local costmap
                self.yield_pubs[robot_id].publish(Twist())
                self.get_logger().debug(f"{robot_id} yielding ({reason})")

    def _publish_telemetry(self) -> None:
        msg = String()
        msg.data = json.dumps(self.coordinator.snapshot())
        self.pub_status.publish(msg)

        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for idx, (name, st) in enumerate(self.coordinator.stations.items()):
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "stations"
            m.id = idx
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = st.x
            m.pose.position.y = st.y
            m.pose.position.z = 0.05
            m.scale.x = 0.45
            m.scale.y = 0.45
            m.scale.z = 0.08
            m.color.r = 0.1
            m.color.g = 0.75
            m.color.b = 0.95
            m.color.a = 0.75
            markers.markers.append(m)
        self.pub_markers.publish(markers)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FleetManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
