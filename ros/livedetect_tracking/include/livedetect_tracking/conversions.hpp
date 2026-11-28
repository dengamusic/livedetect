// Between ROS messages and the plain structs the algorithms use.

#pragma once

#include <string>
#include <vector>

#include <livedetect_interfaces/msg/track.hpp>
#include <livedetect_interfaces/msg/track_array.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "livedetect_tracking/tracker.hpp"

namespace livedetect_tracking
{

inline std::vector<Detection> from_msg(const vision_msgs::msg::Detection2DArray & msg)
{
  std::vector<Detection> out;
  out.reserve(msg.detections.size());
  for (const auto & d : msg.detections) {
    Detection detection{
      d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y, 0.0,
      "object"};
    if (!d.results.empty()) {
      detection.score = d.results[0].hypothesis.score;
      detection.label = d.results[0].hypothesis.class_id;
    }
    out.push_back(std::move(detection));
  }
  return out;
}

// A track as a standard Detection2D, with the track id in `id`.
inline vision_msgs::msg::Detection2D to_detection_msg(
  const Track & t, const std_msgs::msg::Header & header)
{
  vision_msgs::msg::Detection2D d;
  d.header = header;
  d.id = std::to_string(t.id);
  d.bbox.center.position.x = t.cx;
  d.bbox.center.position.y = t.cy;
  d.bbox.size_x = t.w;
  d.bbox.size_y = t.h;
  d.results.resize(1);
  d.results[0].hypothesis.class_id = t.label;
  d.results[0].hypothesis.score = t.score;
  return d;
}

inline livedetect_interfaces::msg::Track to_msg(
  const Track & t, const std_msgs::msg::Header & header)
{
  livedetect_interfaces::msg::Track msg;
  msg.detection = to_detection_msg(t, header);
  msg.velocity.x = t.vx;
  msg.velocity.y = t.vy;
  msg.hits = static_cast<uint32_t>(t.hits);
  msg.coasting = t.coasting;
  return msg;
}

inline std::vector<Track> from_msg(const livedetect_interfaces::msg::TrackArray & msg)
{
  std::vector<Track> out;
  out.reserve(msg.tracks.size());
  for (const auto & m : msg.tracks) {
    const auto & d = m.detection;
    Track t{
      std::stoi(d.id), d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x,
      d.bbox.size_y, m.velocity.x, m.velocity.y, 0.0, "", static_cast<int>(m.hits), m.coasting};
    if (!d.results.empty()) {
      t.score = d.results[0].hypothesis.score;
      t.label = d.results[0].hypothesis.class_id;
    }
    out.push_back(std::move(t));
  }
  return out;
}

}  // namespace livedetect_tracking
