#include "amr_semantic_costmap/semantic_layer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "pluginlib/class_list_macros.hpp"

namespace amr_semantic_costmap
{

void SemanticLayer::onInitialize()
{
  auto node = node_.lock();
  if (!node) {
    return;
  }

  declareParameter("enabled", rclcpp::ParameterValue(true));
  declareParameter("topic", rclcpp::ParameterValue(std::string("semantic_detections")));
  declareParameter("human_ttl_sec", rclcpp::ParameterValue(1.5));
  declareParameter("pallet_ttl_sec", rclcpp::ParameterValue(120.0));
  declareParameter("min_confidence", rclcpp::ParameterValue(0.55));
  declareParameter("human_cost", rclcpp::ParameterValue(190));
  declareParameter("pallet_cost", rclcpp::ParameterValue(254));

  std::string topic;
  int h_cost = 190;
  int p_cost = 254;
  node->get_parameter(name_ + ".enabled", enabled_);
  node->get_parameter(name_ + ".topic", topic);
  node->get_parameter(name_ + ".human_ttl_sec", human_ttl_sec_);
  node->get_parameter(name_ + ".pallet_ttl_sec", pallet_ttl_sec_);
  node->get_parameter(name_ + ".min_confidence", min_confidence_);
  node->get_parameter(name_ + ".human_cost", h_cost);
  node->get_parameter(name_ + ".pallet_cost", p_cost);
  human_cost_ = static_cast<unsigned char>(std::clamp(h_cost, 0, 254));
  pallet_cost_ = static_cast<unsigned char>(std::clamp(p_cost, 0, 254));

  sub_ = node->create_subscription<std_msgs::msg::String>(
    topic, rclcpp::SensorDataQoS(),
    std::bind(&SemanticLayer::detectionCallback, this, std::placeholders::_1));

  current_ = true;
}

static double extractJsonDouble(const std::string & obj, const std::string & key, double def)
{
  std::string pat = "\"" + key + "\"";
  auto pos = obj.find(pat);
  if (pos == std::string::npos) return def;
  pos = obj.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  return std::strtod(obj.c_str() + pos + 1, nullptr);
}

static std::string extractJsonString(const std::string & obj, const std::string & key)
{
  std::string pat = "\"" + key + "\"";
  auto pos = obj.find(pat);
  if (pos == std::string::npos) return "";
  pos = obj.find(':', pos + pat.size());
  if (pos == std::string::npos) return "";
  auto q1 = obj.find('"', pos + 1);
  if (q1 == std::string::npos) return "";
  auto q2 = obj.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return obj.substr(q1 + 1, q2 - q1 - 1);
}

std::vector<SemanticObstacle> SemanticLayer::parseDetections(
  const std::string & payload, const rclcpp::Time & stamp)
{
  std::vector<SemanticObstacle> out;
  std::size_t pos = 0;
  while ((pos = payload.find('{', pos)) != std::string::npos) {
    auto end = payload.find('}', pos);
    if (end == std::string::npos) break;
    std::string obj = payload.substr(pos, end - pos + 1);
    SemanticObstacle obs;
    obs.label = extractJsonString(obj, "label");
    obs.x = extractJsonDouble(obj, "x", 0.0);
    obs.y = extractJsonDouble(obj, "y", 0.0);
    obs.radius = std::max(0.15, extractJsonDouble(obj, "radius", 0.45));
    obs.confidence = extractJsonDouble(obj, "confidence", 1.0);
    obs.stamp = stamp;
    if (!obs.label.empty()) {
      out.push_back(obs);
    }
    pos = end + 1;
  }
  return out;
}

void SemanticLayer::detectionCallback(const std_msgs::msg::String::SharedPtr msg)
{
  auto node = node_.lock();
  rclcpp::Time now = node ? node->now() : rclcpp::Time(0, 0, RCL_ROS_TIME);
  auto incoming = parseDetections(msg->data, now);

  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & det : incoming) {
    if (det.confidence < min_confidence_) continue;
    // Update existing persistent pallet if nearby, otherwise append
    bool updated = false;
    for (auto & existing : obstacles_) {
      if (existing.label == det.label &&
          std::hypot(existing.x - det.x, existing.y - det.y) < 0.35)
      {
        existing = det;
        updated = true;
        break;
      }
    }
    if (!updated) {
      obstacles_.push_back(det);
    }
  }
}

void SemanticLayer::updateBounds(
  double /*robot_x*/, double /*robot_y*/, double /*robot_yaw*/,
  double * min_x, double * min_y, double * max_x, double * max_y)
{
  if (!enabled_) return;
  auto node = node_.lock();
  rclcpp::Time now = node ? node->now() : rclcpp::Time(0, 0, RCL_ROS_TIME);

  std::lock_guard<std::mutex> lock(mutex_);
  obstacles_.erase(
    std::remove_if(
      obstacles_.begin(), obstacles_.end(),
      [&](const SemanticObstacle & o) {
        double ttl = (o.label == "human" || o.label == "worker") ? human_ttl_sec_ : pallet_ttl_sec_;
        return (now - o.stamp).seconds() > ttl;
      }),
    obstacles_.end());

  if (has_prev_bounds_) {
    *min_x = std::min(*min_x, last_min_x_);
    *min_y = std::min(*min_y, last_min_y_);
    *max_x = std::max(*max_x, last_max_x_);
    *max_y = std::max(*max_y, last_max_y_);
  }

  double bmin_x = 1e9, bmin_y = 1e9, bmax_x = -1e9, bmax_y = -1e9;
  for (const auto & o : obstacles_) {
    double pad = (o.label == "human" || o.label == "worker") ? (o.radius + 0.6) : o.radius;
    bmin_x = std::min(bmin_x, o.x - pad);
    bmin_y = std::min(bmin_y, o.y - pad);
    bmax_x = std::max(bmax_x, o.x + pad);
    bmax_y = std::max(bmax_y, o.y + pad);
  }
  if (!obstacles_.empty()) {
    *min_x = std::min(*min_x, bmin_x);
    *min_y = std::min(*min_y, bmin_y);
    *max_x = std::max(*max_x, bmax_x);
    *max_y = std::max(*max_y, bmax_y);
    last_min_x_ = bmin_x;
    last_min_y_ = bmin_y;
    last_max_x_ = bmax_x;
    last_max_y_ = bmax_y;
    has_prev_bounds_ = true;
  } else {
    has_prev_bounds_ = false;
  }
}

void SemanticLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid,
  int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_) return;
  std::lock_guard<std::mutex> lock(mutex_);

  const double res = master_grid.getResolution();
  for (const auto & o : obstacles_) {
    const bool is_human = (o.label == "human" || o.label == "worker");
    const unsigned char cost = is_human ? human_cost_ : pallet_cost_;
    const double eff_radius = is_human ? (o.radius + 0.55) : o.radius;
    const int r_cells = static_cast<int>(std::ceil(eff_radius / res));

    unsigned int mx = 0, my = 0;
    if (!master_grid.worldToMap(o.x, o.y, mx, my)) continue;

    int cx = static_cast<int>(mx);
    int cy = static_cast<int>(my);
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      int gy = cy + dy;
      if (gy < min_j || gy >= max_j) continue;
      for (int dx = -r_cells; dx <= r_cells; ++dx) {
        int gx = cx + dx;
        if (gx < min_i || gx >= max_i) continue;
        if ((dx * dx + dy * dy) * res * res <= eff_radius * eff_radius) {
          unsigned char prev = master_grid.getCost(gx, gy);
          if (prev == nav2_costmap_2d::NO_INFORMATION || cost > prev) {
            master_grid.setCost(gx, gy, cost);
          }
        }
      }
    }
  }
}

void SemanticLayer::reset()
{
  std::lock_guard<std::mutex> lock(mutex_);
  obstacles_.clear();
  has_prev_bounds_ = false;
  current_ = true;
}

}  // namespace amr_semantic_costmap

PLUGINLIB_EXPORT_CLASS(
  amr_semantic_costmap::SemanticLayer,
  nav2_costmap_2d::Layer)
