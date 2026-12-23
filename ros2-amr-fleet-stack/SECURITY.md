# Security & Physical Safety Policy

## Repository & Credential Hygiene
- Never commit `.env` files, SSH keys, TLS certificates, or DDS security keystores (enforced in `.gitignore`).
- Always use SSH key authentication (not passwords) when running `deploy/jetson_orin_nano/deploy_jetson.sh`.

## Network & ROS 2 DDS Security
- For production warehouse Wi-Fi deployments, enable **SROS2** (`ros2 security create_keystore` + enclave certificates per AMR namespace `/amr_01`, `/amr_02`) and isolate fleet traffic on a dedicated WPA3/Enterprise VLAN.
- Restrict `docker/docker-compose.yml` `sim-novnc` port `6080` to localhost (`127.0.0.1:6080:6080`) on untrusted networks or protect noVNC behind an authenticated reverse proxy.

## Physical Rover Safety Controls
- **MCU Watchdog (`300 ms`)**: `firmware/microros_rover/src/main.cpp` zeroes motor PWM if `cmd_vel` stops arriving for more than `300 ms`.
- **Hardware E-Stop (`PIN_ESTOP`)**: Hardware interrupt / active-low stop loop cuts PWM immediately independent of Jetson/ROS 2 state.
- **Nav2 `CollisionMonitor`**: Final velocity gate before `/<ns>/cmd_vel` enforces `PolygonStop` (`0.36 m` front) and `PolygonSlow` (`0.65 m` front) directly from raw LiDAR scans, even during manual `teleop` overrides.
