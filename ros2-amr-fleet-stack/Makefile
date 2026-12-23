SHELL := /bin/bash
ROS_DISTRO ?= jazzy
COMPOSE_FILE := docker/docker-compose.yml

.PHONY: help build test verify benchmark wms sim-slam sim-fleet novnc jetson-build multiarch-build

help:
	@echo "AMR Fleet Stack (ROS 2 $(ROS_DISTRO) + Gazebo Harmonic + Zenoh + CBS MAPF)"
	@echo "  make test            - Run local Python unit & config validation tests"
	@echo "  make verify          - Validate workspace structure, URDF/SDF XML, and YAML configs"
	@echo "  make benchmark       - Run deterministic EKF, 2D ICP, and fleet scheduler benchmarks"
	@echo "  make wms             - Launch standalone WMS Order Dashboard (http://127.0.0.1:8080)"
	@echo "  make novnc           - Start 5-AMR sim + Zenoh + WMS + RViz2 (noVNC :6080, WMS :8080)"
	@echo "  make multiarch-build - Build multi-arch (amd64 + arm64) simulation Docker image"
	@echo "  make build        - Build ROS 2 workspace with colcon (inside Linux/ROS2 env)"
	@echo "  make novnc        - Start Gazebo + Nav2 + RViz2 with browser noVNC GUI (http://localhost:6080)"
	@echo "  make sim-slam     - Launch single AMR in warehouse with EKF + SLAM Toolbox + Nav2"
	@echo "  make sim-fleet    - Launch 2-AMR warehouse fleet with EKF + Nav2 + Fleet Dispatcher"
	@echo "  make jetson-build - Build ARM64 Jetson Orin Nano production Docker image"

test:
	python3 -m unittest discover -s tests -p "test_*.py" -v

verify:
	python3 scripts/verify_workspace.py

benchmark:
	python3 scripts/benchmark_stack.py

wms:
	python3 src/amr_wms/amr_wms/wms_server.py --host 127.0.0.1 --port 8080

multiarch-build:
	docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile.sim -t amr-fleet:sim-jazzy .

build:
	bash scripts/build.sh

novnc:
	docker compose -f $(COMPOSE_FILE) --profile novnc up --build

sim-slam:
	docker compose -f $(COMPOSE_FILE) run --rm sim bash -lc "source /opt/ros/$(ROS_DISTRO)/setup.bash && source install/setup.bash && ros2 launch amr_gazebo sim_single.launch.py slam:=true"

sim-fleet:
	docker compose -f $(COMPOSE_FILE) run --rm sim bash -lc "source /opt/ros/$(ROS_DISTRO)/setup.bash && source install/setup.bash && ros2 launch amr_gazebo sim_fleet.launch.py"

jetson-build:
	docker buildx build --platform linux/arm64 -f docker/Dockerfile.jetson -t amr-fleet:jetson-jazzy .
