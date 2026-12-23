#ifndef AMR_SEMANTIC_COSTMAP__SEMANTIC_LAYER_HPP_
#define AMR_SEMANTIC_COSTMAP__SEMANTIC_LAYER_HPP_

#include <mutex>
#include <string>
#include <vector>

#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

namespace amr_semantic_costmap
{

struct SemanticObstacle
{
  std::string label;
  double x{0.0};
  double y{0.0};
  double radius{0.45};
  double confidence{1.0};
  rclcpp::Time stamp;
};

class SemanticLayer : public nav2_costmap_2d::Layer
{
public:
  SemanticLayer() = default;
  ~SemanticLayer() override = default;

  void onInitialize() override;
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;
  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid,
    int min_i, int min_j, int max_i, int max_j) override;
  void reset() override;
  bool isClearable() override { return true; }

private:
  void detectionCallback(const std_msgs::msg::String::SharedPtr msg);
  static std::vector<SemanticObstacle> parseDetections(
    const std::string & payload, const rclcpp::Time & stamp);

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  std::mutex mutex_;
  std::vector<SemanticObstacle> obstacles_;

  double human_ttl_sec_{1.5};
  double pallet_ttl_sec_{120.0};
  double min_confidence_{0.55};
  unsigned char human_cost_{190};
  unsigned char pallet_cost_{nav2_costmap_2d::LETHAL_OBSTACLE};
  double last_min_x_{0.0}, last_min_y_{0.0}, last_max_x_{0.0}, last_max_y_{0.0};
  bool has_prev_bounds_{false};
};

}  // namespace amr_semantic_costmap

#endif  // AMR_SEMANTIC_COSTMAP__SEMANTIC_LAYER_HPP_
