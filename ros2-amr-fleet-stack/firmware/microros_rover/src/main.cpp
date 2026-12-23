/**
 * micro-ROS Real-Time Rover Firmware (ESP32-S3 / STM32)
 *
 * Production features:
 *  - Cross-MCU compatible (ESP32-S3 + STM32 Nucleo-F446RE)
 *  - Agent connection state machine + rmw_uros_sync_session() time sync
 *  - 50 Hz closed-loop PI wheel velocity control from /<ns>/cmd_vel
 *  - 300 ms command watchdog + hardware E-stop input -> zero PWM
 *  - Quadrature encoder differential-drive odometry -> /<ns>/wheel/odom
 *  - BNO085 I2C IMU acquisition -> /<ns>/imu/data_raw
 */

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <string.h>
#include <micro_ros_platformio.h>

#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <rmw_microros/rmw_microros.h>
#include <geometry_msgs/msg/twist.h>
#include <nav_msgs/msg/odometry.h>
#include <sensor_msgs/msg/imu.h>

#ifdef USE_BNO085_I2C
#include <Adafruit_BNO08x.h>
Adafruit_BNO08x bno08x(-1);
sh2_SensorValue_t sensorValue;
bool bno_ready = false;
#endif

#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif

#ifndef ROBOT_NAMESPACE
#define ROBOT_NAMESPACE "amr_01"
#endif

#ifndef WHEEL_RADIUS
#define WHEEL_RADIUS 0.08f
#endif

#ifndef WHEEL_SEPARATION
#define WHEEL_SEPARATION 0.36f
#endif

#ifndef TICKS_PER_REV
#define TICKS_PER_REV 2048.0f
#endif

constexpr int PIN_LEFT_PWM = 4;
constexpr int PIN_LEFT_DIR = 5;
constexpr int PIN_RIGHT_PWM = 6;
constexpr int PIN_RIGHT_DIR = 7;
constexpr int PIN_ENC_L_A = 10;
constexpr int PIN_ENC_L_B = 11;
constexpr int PIN_ENC_R_A = 12;
constexpr int PIN_ENC_R_B = 13;
constexpr int PIN_ESTOP = 14;

constexpr uint32_t CMD_VEL_TIMEOUT_MS = 300;
constexpr float CONTROL_DT_S = 0.02f;
constexpr float MAX_WHEEL_RAD_S = 18.0f;

enum AgentState {
  WAITING_AGENT,
  AGENT_AVAILABLE,
  AGENT_CONNECTED,
  AGENT_DISCONNECTED
};
AgentState agent_state = WAITING_AGENT;

volatile long g_left_ticks = 0;
volatile long g_right_ticks = 0;

void IRAM_ATTR isr_left_enc() {
  g_left_ticks += (digitalRead(PIN_ENC_L_B) == HIGH) ? 1 : -1;
}

void IRAM_ATTR isr_right_enc() {
  g_right_ticks += (digitalRead(PIN_ENC_R_B) == HIGH) ? 1 : -1;
}

rcl_allocator_t allocator;
rclc_support_t support;
rcl_node_t node;
rclc_executor_t executor;
rcl_subscription_t sub_cmd_vel;
rcl_publisher_t pub_odom;
rcl_publisher_t pub_imu;
rcl_timer_t timer_control;
bool entities_created = false;

geometry_msgs__msg__Twist msg_cmd_vel;
nav_msgs__msg__Odometry msg_odom;
sensor_msgs__msg__Imu msg_imu;

float target_vx = 0.0f;
float target_wz = 0.0f;
uint32_t last_cmd_ms = 0;

float odom_x = 0.0f;
float odom_y = 0.0f;
float odom_yaw = 0.0f;
long prev_left_ticks = 0;
long prev_right_ticks = 0;
float err_int_l = 0.0f;
float err_int_r = 0.0f;

static void assign_static_str(rosidl_runtime_c__String *str, const char *lit) {
  size_t len = strlen(lit);
  str->data = const_cast<char *>(lit);
  str->size = len;
  str->capacity = len + 1;
}

static void set_motor_pwm(int pwm_pin, int dir_pin, float norm_effort) {
  norm_effort = fmaxf(-1.0f, fminf(1.0f, norm_effort));
  digitalWrite(dir_pin, norm_effort >= 0.0f ? HIGH : LOW);
  analogWrite(pwm_pin, static_cast<int>(fabsf(norm_effort) * 255.0f));
}

static void stop_motors() {
  target_vx = 0.0f;
  target_wz = 0.0f;
  err_int_l = 0.0f;
  err_int_r = 0.0f;
  analogWrite(PIN_LEFT_PWM, 0);
  analogWrite(PIN_RIGHT_PWM, 0);
}

void cmd_vel_callback(const void *msgin) {
  const auto *twist = static_cast<const geometry_msgs__msg__Twist *>(msgin);
  target_vx = static_cast<float>(twist->linear.x);
  target_wz = static_cast<float>(twist->angular.z);
  last_cmd_ms = millis();
}

static void poll_imu_hardware() {
#ifdef USE_BNO085_I2C
  if (!bno_ready) {
    return;
  }
  while (bno08x.getSensorEvent(&sensorValue)) {
    if (sensorValue.sensorId == SH2_GAME_ROTATION_VECTOR) {
      msg_imu.orientation.w = sensorValue.un.gameRotationVector.real;
      msg_imu.orientation.x = sensorValue.un.gameRotationVector.i;
      msg_imu.orientation.y = sensorValue.un.gameRotationVector.j;
      msg_imu.orientation.z = sensorValue.un.gameRotationVector.k;
    } else if (sensorValue.sensorId == SH2_GYROSCOPE_CALIBRATED) {
      msg_imu.angular_velocity.x = sensorValue.un.gyroscope.x;
      msg_imu.angular_velocity.y = sensorValue.un.gyroscope.y;
      msg_imu.angular_velocity.z = sensorValue.un.gyroscope.z;
    } else if (sensorValue.sensorId == SH2_LINEAR_ACCELERATION) {
      msg_imu.linear_acceleration.x = sensorValue.un.linearAcceleration.x;
      msg_imu.linear_acceleration.y = sensorValue.un.linearAcceleration.y;
      msg_imu.linear_acceleration.z = sensorValue.un.linearAcceleration.z;
    }
  }
#else
  msg_imu.orientation.w = 1.0;
  msg_imu.linear_acceleration.z = 9.81;
#endif
}

void control_timer_callback(rcl_timer_t * /*timer*/, int64_t /*last_call_time*/) {
  uint32_t now_ms = millis();
  bool estop_active = (digitalRead(PIN_ESTOP) == LOW);
  bool watchdog_tripped = (now_ms - last_cmd_ms) > CMD_VEL_TIMEOUT_MS;

  if (estop_active || watchdog_tripped) {
    stop_motors();
  }

  noInterrupts();
  long curr_l = g_left_ticks;
  long curr_r = g_right_ticks;
  interrupts();

  long dl_ticks = curr_l - prev_left_ticks;
  long dr_ticks = curr_r - prev_right_ticks;
  prev_left_ticks = curr_l;
  prev_right_ticks = curr_r;

  const float rad_per_tick = (2.0f * static_cast<float>(M_PI)) / TICKS_PER_REV;
  float wl_meas = (dl_ticks * rad_per_tick) / CONTROL_DT_S;
  float wr_meas = (dr_ticks * rad_per_tick) / CONTROL_DT_S;

  float wl_des = (target_vx - 0.5f * target_wz * WHEEL_SEPARATION) / WHEEL_RADIUS;
  float wr_des = (target_vx + 0.5f * target_wz * WHEEL_SEPARATION) / WHEEL_RADIUS;
  wl_des = fmaxf(-MAX_WHEEL_RAD_S, fminf(MAX_WHEEL_RAD_S, wl_des));
  wr_des = fmaxf(-MAX_WHEEL_RAD_S, fminf(MAX_WHEEL_RAD_S, wr_des));

  constexpr float KP = 0.06f;
  constexpr float KI = 0.25f;
  if (!estop_active && !watchdog_tripped) {
    float el = wl_des - wl_meas;
    float er = wr_des - wr_meas;
    err_int_l = fmaxf(-2.0f, fminf(2.0f, err_int_l + el * CONTROL_DT_S));
    err_int_r = fmaxf(-2.0f, fminf(2.0f, err_int_r + er * CONTROL_DT_S));

    float ul = (wl_des / MAX_WHEEL_RAD_S) + KP * el + KI * err_int_l;
    float ur = (wr_des / MAX_WHEEL_RAD_S) + KP * er + KI * err_int_r;
    set_motor_pwm(PIN_LEFT_PWM, PIN_LEFT_DIR, ul);
    set_motor_pwm(PIN_RIGHT_PWM, PIN_RIGHT_DIR, ur);
  }

  float vl = wl_meas * WHEEL_RADIUS;
  float vr = wr_meas * WHEEL_RADIUS;
  float vx = 0.5f * (vr + vl);
  float vyaw = (vr - vl) / WHEEL_SEPARATION;

  float ds = vx * CONTROL_DT_S;
  float dyaw = vyaw * CONTROL_DT_S;
  float mid_yaw = odom_yaw + 0.5f * dyaw;
  odom_x += ds * cosf(mid_yaw);
  odom_y += ds * sinf(mid_yaw);
  odom_yaw = atan2f(sinf(odom_yaw + dyaw), cosf(odom_yaw + dyaw));

  int64_t ns = rmw_uros_epoch_nanos();
  msg_odom.header.stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  msg_odom.header.stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  msg_odom.pose.pose.position.x = odom_x;
  msg_odom.pose.pose.position.y = odom_y;
  msg_odom.pose.pose.orientation.z = sinf(odom_yaw * 0.5f);
  msg_odom.pose.pose.orientation.w = cosf(odom_yaw * 0.5f);

  msg_odom.twist.twist.linear.x = vx;
  msg_odom.twist.twist.angular.z = vyaw;
  msg_odom.twist.covariance[0] = 0.015;
  msg_odom.twist.covariance[7] = 0.005;
  msg_odom.twist.covariance[35] = 0.025;
  (void)rcl_publish(&pub_odom, &msg_odom, nullptr);

  poll_imu_hardware();
  msg_imu.header.stamp = msg_odom.header.stamp;
  msg_imu.orientation_covariance[8] = 0.005;
  msg_imu.angular_velocity_covariance[8] = 0.002;
  msg_imu.linear_acceleration_covariance[0] = 0.02;
  (void)rcl_publish(&pub_imu, &msg_imu, nullptr);
}

static bool create_ros_entities() {
  allocator = rcl_get_default_allocator();
  if (rclc_support_init(&support, 0, nullptr, &allocator) != RCL_RET_OK) return false;
  if (rclc_node_init_default(&node, "rover_mcu_node", ROBOT_NAMESPACE, &support) != RCL_RET_OK) return false;

  rclc_subscription_init_default(
      &sub_cmd_vel, &node,
      ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist), "cmd_vel");
  rclc_publisher_init_default(
      &pub_odom, &node,
      ROSIDL_GET_MSG_TYPE_SUPPORT(nav_msgs, msg, Odometry), "wheel/odom");
  rclc_publisher_init_default(
      &pub_imu, &node,
      ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, Imu), "imu/data_raw");

  assign_static_str(&msg_odom.header.frame_id, "odom");
  assign_static_str(&msg_odom.child_frame_id, "base_footprint");
  assign_static_str(&msg_imu.header.frame_id, "imu_link");

  rclc_timer_init_default(&timer_control, &support, RCL_MS_TO_NS(20), control_timer_callback);
  rclc_executor_init(&executor, &support.context, 2, &allocator);
  rclc_executor_add_subscription(&executor, &sub_cmd_vel, &msg_cmd_vel, &cmd_vel_callback, ON_NEW_DATA);
  rclc_executor_add_timer(&executor, &timer_control);
  rmw_uros_sync_session(500);
  entities_created = true;
  return true;
}

static void destroy_ros_entities() {
  if (!entities_created) return;
  stop_motors();
  rmw_context_t *rmw_ctx = rcl_context_get_rmw_context(&support.context);
  (void)rmw_uros_set_context_entity_destroy_session_timeout(rmw_ctx, 0);
  (void)rcl_timer_fini(&timer_control);
  (void)rcl_publisher_fini(&pub_imu, &node);
  (void)rcl_publisher_fini(&pub_odom, &node);
  (void)rcl_subscription_fini(&sub_cmd_vel, &node);
  (void)rclc_executor_fini(&executor);
  (void)rcl_node_fini(&node);
  (void)rclc_support_fini(&support);
  entities_created = false;
}

void setup() {
  Serial.begin(921600);
  set_microros_serial_transports(Serial);
  Wire.begin();

#ifdef USE_BNO085_I2C
  bno_ready = bno08x.begin_I2C();
  if (bno_ready) {
    bno08x.enableReport(SH2_GAME_ROTATION_VECTOR, 10000);
    bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 10000);
    bno08x.enableReport(SH2_LINEAR_ACCELERATION, 10000);
  }
#endif

  pinMode(PIN_LEFT_PWM, OUTPUT);
  pinMode(PIN_LEFT_DIR, OUTPUT);
  pinMode(PIN_RIGHT_PWM, OUTPUT);
  pinMode(PIN_RIGHT_DIR, OUTPUT);
  pinMode(PIN_ESTOP, INPUT_PULLUP);
  pinMode(PIN_ENC_L_A, INPUT_PULLUP);
  pinMode(PIN_ENC_L_B, INPUT_PULLUP);
  pinMode(PIN_ENC_R_A, INPUT_PULLUP);
  pinMode(PIN_ENC_R_B, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(PIN_ENC_L_A), isr_left_enc, RISING);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_R_A), isr_right_enc, RISING);
  stop_motors();
}

void loop() {
  switch (agent_state) {
    case WAITING_AGENT:
      if (rmw_uros_ping_agent(100, 1) == RMW_RET_OK) {
        agent_state = AGENT_AVAILABLE;
      }
      break;
    case AGENT_AVAILABLE:
      agent_state = create_ros_entities() ? AGENT_CONNECTED : WAITING_AGENT;
      break;
    case AGENT_CONNECTED:
      if (rmw_uros_ping_agent(50, 1) == RMW_RET_OK) {
        rclc_executor_spin_some(&executor, RCL_MS_TO_NS(5));
      } else {
        agent_state = AGENT_DISCONNECTED;
      }
      break;
    case AGENT_DISCONNECTED:
      destroy_ros_entities();
      agent_state = WAITING_AGENT;
      break;
  }
}
