.PHONY: help test verify demo-mapping demo-tracking demo-tactical gcs sitl-up

help:
	@echo "Multi-Drone Swarm Coordination with Fault Tolerance (PX4 + Gazebo + ORCA + Zenoh/Raft)"
	@echo "  make test          - Run full unit & fault-tolerance integration test suite"
	@echo "  make verify        - Validate PX4/Gazebo SDF/XML configs and package structure"
	@echo "  make demo-mapping  - Simulate 7 drones mapping 100x100m with 2 mid-flight faults"
	@echo "  make demo-tracking - Simulate 8 drones tracking evasive target with 2 mid-flight faults"
	@echo "  make demo-tactical - Run 8-drone GPS-denied urban run (kill GCS + 3 drones + RF jammer)"
	@echo "  make gcs           - Launch live interactive Tactical Ground-Control Interface (port 8765)"
	@echo "  make sitl-up       - Build and run PX4 v1.15 + Gazebo Harmonic multi-drone SITL via Docker"

test:
	python3 -m unittest discover -s tests -p "test_*.py" -v

verify:
	python3 scripts/verify_swarm.py

demo-mapping:
	python3 scripts/run_demo.py --num-drones 7 --mode mapping --duration 40 --html /tmp/swarm_mapping_replay.html

demo-tracking:
	python3 scripts/run_demo.py --num-drones 8 --mode tracking --duration 35 --html /tmp/swarm_tracking_replay.html

demo-tactical:
	python3 scripts/run_tactical_demo.py --num-drones 8 --duration 28 --html /tmp/tactical_swarm_replay.html

gcs:
	python3 src/drone_swarm/gcs/tactical_gcs_server.py --num-drones 8 --port 8765

sitl-up:
	docker compose -f px4_gazebo/docker/docker-compose.yml up --build
