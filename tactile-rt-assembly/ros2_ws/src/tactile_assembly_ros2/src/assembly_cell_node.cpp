#include <atomic>
#include <chrono>
#include <memory>
#include <string>

#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "tactile_rt/insertion_pipeline.hpp"
#include "tactile_rt/rt_loop.hpp"
#include "tactile_rt/spsc_ring_buffer.hpp"

namespace {

struct TelemetrySample {
  uint64_t cycle{0};
  double wakeup_jitter_us{0.0};
  double compute_us{0.0};
  double fz_n{0.0};
  double z_mm{0.0};
  bool clamp_active{false};
};

}  // namespace

class AssemblyCellNode : public rclcpp::Node {
 public:
  AssemblyCellNode() : Node("assembly_cell_node") {
    declare_parameter<int>("control_rate_hz", 1000);
    declare_parameter<int>("cpu_core", 2);
    declare_parameter<int>("sched_priority", 90);
    declare_parameter<std::string>("residual_weights_path", "");

    const int rate_hz = get_parameter("control_rate_hz").as_int();
    const int cpu_core = get_parameter("cpu_core").as_int();
    const int sched_priority = get_parameter("sched_priority").as_int();
    const std::string weights_path = get_parameter("residual_weights_path").as_string();

    tactile_rt::PipelineConfig cfg{};
    if (!weights_path.empty()) {
      pipeline_.LoadResidualPolicy(weights_path);
    }
    pipeline_.Configure(cfg);

    wrench_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>("/assembly/command_wrench", 10);
    telemetry_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/assembly/rt_telemetry", 10);

    // Non-RT telemetry drain timer at 50 Hz; never blocks the 1 kHz SCHED_FIFO loop.
    telemetry_timer_ = create_wall_timer(
        std::chrono::milliseconds(20),
        [this]() { DrainTelemetry(); });

    tactile_rt::RtLoopConfig rt_cfg{};
    rt_cfg.period_ns = static_cast<uint64_t>(1'000'000'000ULL / rate_hz);
    rt_cfg.cpu_core = cpu_core;
    rt_cfg.sched_priority = sched_priority;
    rt_cfg.enable_rt_scheduling = true;

    running_.store(true, std::memory_order_release);
    rt_thread_ = std::thread([this, rt_cfg]() {
      tactile_rt::RtLoopRunner runner(rt_cfg, 10000);
      tactile_rt::SensorInput sensor{};
      runner.RunUntilStop(running_, [&](uint64_t cycle, const tactile_rt::CycleTiming& timing) {
        const auto out = pipeline_.Step(sensor);
        TelemetrySample sample{
            cycle,
            static_cast<double>(timing.wakeup_jitter_ns) * 1e-3,
            static_cast<double>(timing.compute_ns) * 1e-3,
            out.command_wrench.force.z(),
            sensor.ee_pose.position.z() * 1e3,
            out.safety_clamped,
        };
        telemetry_ring_.TryPush(sample);
      });
    });

    RCLCPP_INFO(get_logger(), "Started 1 kHz real-time assembly thread (core=%d, prio=%d)", cpu_core, sched_priority);
  }

  ~AssemblyCellNode() override {
    running_.store(false, std::memory_order_release);
    if (rt_thread_.joinable()) {
      rt_thread_.join();
    }
  }

 private:
  void DrainTelemetry() {
    TelemetrySample sample{};
    TelemetrySample latest{};
    bool has_any = false;
    while (telemetry_ring_.TryPop(sample)) {
      latest = sample;
      has_any = true;
    }
    if (!has_any) {
      return;
    }
    std_msgs::msg::Float64MultiArray msg;
    msg.data = {
        static_cast<double>(latest.cycle),
        latest.wakeup_jitter_us,
        latest.compute_us,
        latest.fz_n,
        latest.z_mm,
        latest.clamp_active ? 1.0 : 0.0,
    };
    telemetry_pub_->publish(msg);
  }

  tactile_rt::InsertionPipeline pipeline_;
  tactile_rt::SpscRingBuffer<TelemetrySample, 4096> telemetry_ring_;
  std::atomic<bool> running_{false};
  std::thread rt_thread_;
  rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr telemetry_pub_;
  rclcpp::TimerBase::SharedPtr telemetry_timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<AssemblyCellNode>());
  rclcpp::shutdown();
  return 0;
}
