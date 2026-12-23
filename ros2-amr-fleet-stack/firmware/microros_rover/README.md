# micro-ROS Differential Drive Rover Firmware (ESP32-S3 / STM32)

Real-time microcontroller firmware connecting wheel encoders, H-bridge motor drivers,
an IMU (BNO085), and a hardware E-stop to the Jetson Orin Nano over micro-ROS serial (`115200` / `921600` baud).

## Published / Subscribed Topics (per `ROBOT_NAMESPACE`)
- Subscribes: `/<ns>/cmd_vel` (`geometry_msgs/msg/Twist`) with **300 ms safety watchdog**
- Publishes @ 50 Hz: `/<ns>/wheel/odom` (`nav_msgs/msg/Odometry`)
- Publishes @ 100 Hz: `/<ns>/imu/data_raw` (`sensor_msgs/msg/Imu`)

## Build & Flash
```bash
pio run -e esp32s3_rover -t upload
# or for STM32 Nucleo-F446RE:
pio run -e stm32_nucleo_f446re -t upload
```
