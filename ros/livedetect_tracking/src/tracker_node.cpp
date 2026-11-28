// Tracker component: detections in, tracks with stable ids out.
//
// Subscribes  detections    vision_msgs/Detection2DArray
// Publishes   tracks        vision_msgs/Detection2DArray  confirmed tracks; id = track id
//             track_states  livedetect_interfaces/TrackArray  the same, plus velocity,
//                                                         hit count and coasting flag

#include <chrono>
#include <memory>

#include <livedetect_interfaces/msg/track_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "livedetect_tracking/conversions.hpp"
#include "livedetect_tracking/tracker.hpp"

namespace livedetect_tracking
{

using livedetect_interfaces::msg::TrackArray;
using vision_msgs::msg::Detection2DArray;

class TrackerNode : public rclcpp::Node
{
public:
  explicit TrackerNode(const rclcpp::NodeOptions & options)
  : Node("tracker", options)
  {
    TrackerParams p;
    p.gate_px = fixed("gate_px", p.gate_px, "how far a detection may be from a track, pixels");
    p.gate_px_s = fixed("gate_px_s", p.gate_px_s, "added to the gate per second since last frame");
    p.confirm_hits = static_cast<int>(
      fixed("confirm_hits", int64_t{p.confirm_hits}, "detections before a track is reported"));
    p.max_coast_s = fixed("max_coast_s", p.max_coast_s, "track survives this long unseen");
    p.alpha = fixed("alpha", p.alpha, "how strongly a detection corrects position");
    p.beta = fixed("beta", p.beta, "how strongly a detection corrects velocity");
    p.max_gap_s = fixed("max_gap_s", p.max_gap_s, "a longer pause between frames drops all tracks");
    tracker_ = std::make_unique<Tracker>(p);

    // Tracks are small, and whoever steers on them needs every one: reliable,
    // with a short history for a subscriber that falls a little behind.
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
    tracks_pub_ = create_publisher<Detection2DArray>("tracks", qos);
    states_pub_ = create_publisher<TrackArray>("track_states", qos);
    detections_sub_ = create_subscription<Detection2DArray>(
      "detections", qos,
      [this](Detection2DArray::ConstSharedPtr msg) {on_detections(*msg);});
  }

private:
  template<typename T>
  T fixed(const std::string & name, T default_value, const std::string & description)
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.description = description;
    descriptor.read_only = true;
    return declare_parameter(name, default_value, descriptor);
  }

  void on_detections(const Detection2DArray & msg)
  {
    const auto started = std::chrono::steady_clock::now();
    // The tracker's limits are in seconds, so it runs on the time the frame
    // was taken. A publisher that leaves the stamp empty gets arrival time.
    double t = rclcpp::Time(msg.header.stamp).seconds();
    if (t == 0.0) {
      t = now().seconds();
    }
    const auto tracks = tracker_->update(from_msg(msg), t);

    // unique_ptr: inside a component container these go to the follow
    // component without a copy (intra-process communication).
    auto boxes = std::make_unique<Detection2DArray>();
    auto states = std::make_unique<TrackArray>();
    boxes->header = states->header = msg.header;
    for (const auto & track : tracks) {
      boxes->detections.push_back(to_detection_msg(track, msg.header));
      states->tracks.push_back(to_msg(track, msg.header));
    }
    tracks_pub_->publish(std::move(boxes));
    states_pub_->publish(std::move(states));

    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - started).count();
    RCLCPP_DEBUG(get_logger(), "%zu tracks in %ld us", tracks.size(), static_cast<long>(us));
  }

  std::unique_ptr<Tracker> tracker_;
  rclcpp::Publisher<Detection2DArray>::SharedPtr tracks_pub_;
  rclcpp::Publisher<TrackArray>::SharedPtr states_pub_;
  rclcpp::Subscription<Detection2DArray>::SharedPtr detections_sub_;
};

}  // namespace livedetect_tracking

RCLCPP_COMPONENTS_REGISTER_NODE(livedetect_tracking::TrackerNode)
