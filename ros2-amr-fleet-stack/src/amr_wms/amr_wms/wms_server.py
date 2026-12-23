#!/usr/bin/env python3
"""Browser-based WMS Order Dashboard server (ROS 2 live bridge + standalone demo fallback)."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List

# Allow standalone execution without ament install
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src" / "amr_fleet") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "amr_fleet"))

from amr_fleet.fleet_core import ConflictZone, FleetCoordinator, StationPose


DEFAULT_STATIONS = {
    "dock_south": StationPose("dock_south", -7.5, -2.5, 0.0),
    "dock_north": StationPose("dock_north", -7.5, 2.5, 0.0),
    "aisle_west_south": StationPose("aisle_west_south", -3.0, -2.25, 0.0),
    "aisle_west_north": StationPose("aisle_west_north", -3.0, 2.25, 0.0),
    "central_cross": StationPose("central_cross", 0.25, 0.0, 0.0),
    "aisle_east_south": StationPose("aisle_east_south", 3.5, -2.25, 0.0),
    "aisle_east_north": StationPose("aisle_east_north", 3.5, 2.25, 0.0),
    "packing_south": StationPose("packing_south", 7.5, -2.5, 3.1416),
    "packing_north": StationPose("packing_north", 7.5, 2.5, 3.1416),
    "charging_bay": StationPose("charging_bay", -7.5, -6.0, 1.5708),
}


class WMSBackend:
    """Thread-safe state store backed either by live ROS 2 topics or standalone simulator."""

    def __init__(self, ros_bridge: Any = None) -> None:
        self.lock = threading.Lock()
        self.ros_bridge = ros_bridge
        self.semantic_obstacles: List[dict] = []
        self.live_snapshot: Dict[str, Any] | None = None

        self.demo_coord = FleetCoordinator(
            stations=DEFAULT_STATIONS,
            conflict_zones={"central": ConflictZone("central", -1.1, 1.6, -1.3, 1.3)},
        )
        initial_poses = {
            "amr_01": (-7.5, -2.5),
            "amr_02": (-7.5, 2.5),
            "amr_03": (-7.5, 0.0),
            "amr_04": (-5.5, -4.5),
            "amr_05": (-5.5, 4.5),
            "amr_jetson": (-7.5, -5.0),
        }
        for rid, (rx, ry) in initial_poses.items():
            self.demo_coord.register_robot(rid, rx, ry, 0.0)

    def get_state(self) -> dict:
        with self.lock:
            if self.live_snapshot is not None:
                out = dict(self.live_snapshot)
                out["mode"] = "ROS 2 LIVE (rmw_zenoh_cpp)"
            else:
                self.demo_coord.assign_pending_tasks()
                out = self.demo_coord.snapshot()
                out["mode"] = "STANDALONE DEMO"
            out["semantic"] = list(self.semantic_obstacles)
            return out

    def submit_order(self, pickup: str, dropoff: str, priority: int = 1) -> dict:
        with self.lock:
            if self.ros_bridge is not None:
                self.ros_bridge.publish_task(pickup, dropoff, priority)
                return {"ok": True, "dispatched": "ros2"}
            task = self.demo_coord.submit_task(pickup, dropoff, priority=priority)
            self.demo_coord.assign_pending_tasks()
            return {"ok": True, "task_id": task.task_id}

    def set_battery(self, robot_id: str, battery_pct: float) -> dict:
        with self.lock:
            if self.ros_bridge is not None:
                self.ros_bridge.publish_battery(robot_id, battery_pct)
                return {"ok": True}
            if robot_id in self.demo_coord.robots:
                r = self.demo_coord.robots[robot_id]
                self.demo_coord.update_robot_pose(robot_id, r.x, r.y, r.yaw, battery_pct=battery_pct)
                self.demo_coord.assign_pending_tasks()
                return {"ok": True}
            return {"ok": False, "error": f"Unknown robot {robot_id}"}

    def add_semantic_obstacle(self, obs: dict) -> dict:
        with self.lock:
            self.semantic_obstacles.append(obs)
            self.semantic_obstacles = self.semantic_obstacles[-25:]
            if self.ros_bridge is not None:
                self.ros_bridge.publish_semantic([obs])
            return {"ok": True}


def make_handler(backend: WMSBackend, html_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/state":
                self._send_json(200, backend.get_state())
                return
            if self.path in ("/", "/index.html"):
                body = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/orders":
                res = backend.submit_order(data["pickup"], data["dropoff"], int(data.get("priority", 1)))
                self._send_json(200, res)
                return
            if self.path == "/api/battery":
                res = backend.set_battery(str(data["robot_id"]), float(data["battery_pct"]))
                self._send_json(200, res)
                return
            if self.path == "/api/semantic":
                res = backend.add_semantic_obstacle(data)
                self._send_json(200, res)
                return
            self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="AMR Fleet Browser WMS Order Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args, ros_args = parser.parse_known_args()

    html_path = Path(__file__).resolve().parent / "web" / "index.html"
    ros_bridge = None
    backend = WMSBackend()

    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String

        class RosWMSBridge(Node):
            def __init__(self) -> None:
                super().__init__("wms_server_node")
                self.pub_task = self.create_publisher(String, "/fleet/task_request", 10)
                self.pub_batt = self.create_publisher(String, "/fleet/battery_override", 10)
                self.pub_sem = self.create_publisher(String, "/amr_01/semantic_detections", 10)
                self.create_subscription(String, "/fleet/status", self._on_status, 10)

            def _on_status(self, msg: String) -> None:
                with backend.lock:
                    backend.live_snapshot = json.loads(msg.data)

            def publish_task(self, pickup: str, dropoff: str, priority: int) -> None:
                m = String()
                m.data = json.dumps({"pickup": pickup, "dropoff": dropoff, "priority": priority})
                self.pub_task.publish(m)

            def publish_battery(self, robot_id: str, battery_pct: float) -> None:
                m = String()
                m.data = json.dumps({"robot_id": robot_id, "battery_pct": battery_pct})
                self.pub_batt.publish(m)

            def publish_semantic(self, obs_list: list[dict]) -> None:
                m = String()
                m.data = json.dumps(obs_list)
                self.pub_sem.publish(m)

        rclpy.init(args=ros_args)
        ros_bridge = RosWMSBridge()
        backend.ros_bridge = ros_bridge
        threading.Thread(target=rclpy.spin, args=(ros_bridge,), daemon=True).start()
    except ImportError:
        pass

    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend, html_path))
    print(f"WMS Order Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
