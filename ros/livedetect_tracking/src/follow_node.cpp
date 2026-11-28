// Follow component: steers the tracking camera onto one track.
//
// Subscribes  track_states     livedetect_interfaces/TrackArray
//             image            sensor_msgs/Image (only to draw the pictures)
//             camera_info      sensor_msgs/CameraInfo (for pan and tilt)
//             follow/point     geometry_msgs/PointStamped  follow the track nearest to this pixel
// Publishes   follow/view      livedetect_interfaces/View  window, zoom, target, pan, tilt
//             tf               camera optical frame -> follow optical frame (pan, tilt)
//             follow/image     sensor_msgs/Image  the tracking camera's picture
//             image_annotated  sensor_msgs/Image  the frame with tracks and window drawn
//
// Steering runs on every TrackArray and does not wait for video. The pictures
// are drawn from the image with the same stamp as the tracks, kept in a short
// buffer, and only while something subscribes to them.

#include <deque>
#include <memory>
#include <string>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <livedetect_interfaces/msg/track_array.hpp>
#include <livedetect_interfaces/msg/view.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/transform_broadcaster.h>

#include "livedetect_tracking/conversions.hpp"
#include "livedetect_tracking/follower.hpp"
#include "livedetect_tracking/render.hpp"

namespace livedetect_tracking
{

using geometry_msgs::msg::PointStamped;
using livedetect_interfaces::msg::TrackArray;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

class FollowNode : public rclcpp::Node
{
public:
  explicit FollowNode(const rclcpp::NodeOptions & options)
  : Node("follow", options)
  {
    FollowerParams p;
    p.fill = fixed("fill", p.fill, "share of the view's height the target fills");
    p.max_zoom = fixed("max_zoom", p.max_zoom, "closest zoom");
    p.pan_time_s = fixed("pan_time_s", p.pan_time_s, "time constant of the pan, seconds");
    p.zoom_time_s = fixed("zoom_time_s", p.zoom_time_s, "time constant of the zoom, seconds");
    p.max_pan = fixed("max_pan", p.max_pan, "top pan speed, frame widths per second");
    p.hold_s = fixed("hold_s", p.hold_s, "wait this long after losing the target");
    follower_ = std::make_unique<Follower>(p);
    view_width_ = fixed("view_width", int64_t{480}, "width of follow/image, pixels");
    frame_id_ = fixed("frame_id", std::string("follow_optical_frame"), "tf frame of the view");
    buffer_size_ = static_cast<size_t>(
      fixed("image_buffer", int64_t{30}, "frames kept to match tracks to their image"));

    tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    // Video: best effort and shallow, as camera drivers publish it. A late
    // frame is worth less than the next one.
    const auto video = rclcpp::SensorDataQoS();
    // Steering: reliable, every message counts.
    const auto state = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
    view_pub_ = create_publisher<livedetect_interfaces::msg::View>("follow/view", state);
    follow_image_pub_ = create_publisher<Image>("follow/image", video);
    annotated_pub_ = create_publisher<Image>("image_annotated", video);

    image_sub_ = create_subscription<Image>(
      "image", video, [this](Image::ConstSharedPtr msg) {
        images_.push_back(msg);
        while (images_.size() > buffer_size_) {
          images_.pop_front();
        }
      });
    info_sub_ = create_subscription<CameraInfo>(
      "camera_info", video, [this](CameraInfo::ConstSharedPtr msg) {info_ = msg;});
    tracks_sub_ = create_subscription<TrackArray>(
      "track_states", state, [this](TrackArray::ConstSharedPtr msg) {on_tracks(*msg);});
    point_sub_ = create_subscription<PointStamped>(
      "follow/point", state,
      [this](PointStamped::ConstSharedPtr msg) {follower_->lock_at(msg->point.x, msg->point.y);});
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

  void on_tracks(const TrackArray & msg)
  {
    // The frame size comes from the camera info, or from the matching image.
    Image::ConstSharedPtr image;
    for (auto it = images_.rbegin(); it != images_.rend(); ++it) {
      if ((*it)->header.stamp == msg.header.stamp) {
        image = *it;
        break;
      }
    }
    int width = info_ ? static_cast<int>(info_->width) : 0;
    int height = info_ ? static_cast<int>(info_->height) : 0;
    if (image) {
      width = static_cast<int>(image->width);
      height = static_cast<int>(image->height);
    }
    if (width == 0 || height == 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "no camera_info and no image yet: cannot steer");
      return;
    }

    const auto tracks = from_msg(msg);
    const double t = rclcpp::Time(msg.header.stamp).seconds();
    const View view = follower_->update(tracks, width, height, t);

    livedetect_interfaces::msg::View view_msg;
    view_msg.header = msg.header;
    view_msg.center_x = view.cx;
    view_msg.center_y = view.cy;
    view_msg.width = view.w;
    view_msg.height = view.h;
    view_msg.zoom = view.zoom;
    view_msg.target_id = view.target;
    if (info_ && info_->k[0] > 0.0) {
      const auto & k = info_->k;  // row-major 3x3: fx 0 cx / 0 fy cy / 0 0 1
      const PanTilt angles = pan_tilt(view.cx, view.cy, k[0], k[4], k[2], k[5]);
      view_msg.pan = angles.pan;
      view_msg.tilt = angles.tilt;
      publish_transform(msg.header, info_->header.frame_id, angles);
    }
    view_pub_->publish(view_msg);

    if (image && (subscribed(follow_image_pub_) || subscribed(annotated_pub_))) {
      const auto frame = cv_bridge::toCvShare(image, "bgr8")->image;
      if (subscribed(follow_image_pub_)) {
        auto header = msg.header;
        header.frame_id = frame_id_;
        follow_image_pub_->publish(
          *cv_bridge::CvImage(header, "bgr8", draw_view(frame, tracks, view, view_width_))
          .toImageMsg());
      }
      if (subscribed(annotated_pub_)) {
        annotated_pub_->publish(
          *cv_bridge::CvImage(msg.header, "bgr8", draw_overview(frame, tracks, view))
          .toImageMsg());
      }
    }
  }

  // A camera on a mount at the main camera's position, turned onto the view's
  // centre. Pan about the optical y axis, then tilt about the panned x axis;
  // tilt down is positive in pixels and a negative rotation about x.
  void publish_transform(
    const std_msgs::msg::Header & header, const std::string & parent, const PanTilt & angles)
  {
    tf2::Quaternion pan, tilt;
    pan.setRotation(tf2::Vector3(0, 1, 0), angles.pan);
    tilt.setRotation(tf2::Vector3(1, 0, 0), -angles.tilt);
    const tf2::Quaternion q = pan * tilt;
    geometry_msgs::msg::TransformStamped transform;
    transform.header.stamp = header.stamp;
    transform.header.frame_id = parent;
    transform.child_frame_id = frame_id_;
    transform.transform.rotation.x = q.x();
    transform.transform.rotation.y = q.y();
    transform.transform.rotation.z = q.z();
    transform.transform.rotation.w = q.w();
    tf_->sendTransform(transform);
  }

  static bool subscribed(const rclcpp::Publisher<Image>::SharedPtr & publisher)
  {
    return publisher->get_subscription_count() + publisher->get_intra_process_subscription_count() >
           0;
  }

  std::unique_ptr<Follower> follower_;
  int64_t view_width_;
  std::string frame_id_;
  size_t buffer_size_;
  std::deque<Image::ConstSharedPtr> images_;
  CameraInfo::ConstSharedPtr info_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
  rclcpp::Publisher<livedetect_interfaces::msg::View>::SharedPtr view_pub_;
  rclcpp::Publisher<Image>::SharedPtr follow_image_pub_, annotated_pub_;
  rclcpp::Subscription<Image>::SharedPtr image_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<TrackArray>::SharedPtr tracks_sub_;
  rclcpp::Subscription<PointStamped>::SharedPtr point_sub_;
};

}  // namespace livedetect_tracking

RCLCPP_COMPONENTS_REGISTER_NODE(livedetect_tracking::FollowNode)
