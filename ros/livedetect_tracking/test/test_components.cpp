// The two components loaded the way a component container loads them, wired
// together over real topics in one process, and driven like the detector and
// camera would drive them.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <class_loader/class_loader.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <livedetect_interfaces/msg/track_array.hpp>
#include <livedetect_interfaces/msg/view.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/node_factory.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <vision_msgs/msg/detection2_d_array.hpp>

using namespace std::chrono_literals;
using livedetect_interfaces::msg::TrackArray;
using livedetect_interfaces::msg::View;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using vision_msgs::msg::Detection2DArray;

class Components : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  // Load a component by its registered class name, as component_container does.
  rclcpp_components::NodeInstanceWrapper load(const std::string & name)
  {
    const auto factory = loader_.createInstance<rclcpp_components::NodeFactory>(
      "rclcpp_components::NodeFactoryTemplate<livedetect_tracking::" + name + ">");
    auto instance = factory->create_node_instance(rclcpp::NodeOptions());
    executor_.add_node(instance.get_node_base_interface());
    return instance;
  }

  template<typename Predicate>
  bool spin_until(Predicate done, std::chrono::milliseconds timeout = 10s)
  {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      executor_.spin_some(10ms);
      if (done()) {
        return true;
      }
    }
    return false;
  }

  class_loader::ClassLoader loader_{COMPONENTS_LIBRARY};
  rclcpp::executors::SingleThreadedExecutor executor_;
};

TEST_F(Components, TrackAndFollowATargetCrossingTheFrame)
{
  auto tracker = load("TrackerNode");
  auto follow = load("FollowNode");
  auto probe = std::make_shared<rclcpp::Node>("probe");
  executor_.add_node(probe);

  const auto reliable = rclcpp::QoS(10).reliable();
  auto detections_pub = probe->create_publisher<Detection2DArray>("detections", reliable);
  auto image_pub = probe->create_publisher<Image>("image", rclcpp::SensorDataQoS());
  auto info_pub = probe->create_publisher<CameraInfo>("camera_info", rclcpp::SensorDataQoS());
  std::vector<TrackArray> states;
  std::vector<View> views;
  std::vector<Image> follow_images;
  auto s1 = probe->create_subscription<TrackArray>(
    "track_states", reliable, [&](const TrackArray & m) {states.push_back(m);});
  auto s2 = probe->create_subscription<View>(
    "follow/view", reliable, [&](const View & m) {views.push_back(m);});
  auto s3 = probe->create_subscription<Image>(
    "follow/image", rclcpp::SensorDataQoS(), [&](const Image & m) {follow_images.push_back(m);});
  tf2_ros::Buffer tf_buffer(probe->get_clock());
  tf2_ros::TransformListener tf_listener(tf_buffer, probe, false);
  ASSERT_TRUE(spin_until([&] {return detections_pub->get_subscription_count() > 0;}));

  // A 16-pixel target crossing the right half of a 320 x 240 frame at 60 px/s.
  constexpr int width = 320, height = 240;
  for (int i = 0; i < 45; ++i) {
    std_msgs::msg::Header header;
    header.frame_id = "camera_optical_frame";
    header.stamp = rclcpp::Time(1000, 0) + rclcpp::Duration::from_seconds(i / 30.0);

    CameraInfo info;
    info.header = header;
    info.width = width;
    info.height = height;
    info.k = {200.0, 0.0, 160.0, 0.0, 200.0, 120.0, 0.0, 0.0, 1.0};
    info_pub->publish(info);
    Image image;
    image.header = header;
    image.width = width;
    image.height = height;
    image.encoding = "bgr8";
    image.step = width * 3;
    image.data.assign(width * height * 3, 128);
    image_pub->publish(image);

    Detection2DArray detections;
    detections.header = header;
    detections.detections.resize(1);
    auto & d = detections.detections[0];
    d.bbox.center.position.x = 200.0 + 2.0 * i;
    d.bbox.center.position.y = 100.0;
    d.bbox.size_x = d.bbox.size_y = 16.0;
    d.results.resize(1);
    d.results[0].hypothesis.class_id = "drone";
    d.results[0].hypothesis.score = 0.9;
    // Let the image and camera info arrive first, as they do from a camera.
    spin_until([] {return false;}, 20ms);
    detections_pub->publish(detections);
    const size_t before = views.size();
    ASSERT_TRUE(spin_until([&] {return views.size() > before;})) << "no view for frame " << i;
  }

  ASSERT_FALSE(states.empty());
  const auto & last = states.back();
  ASSERT_EQ(last.tracks.size(), 1u);
  EXPECT_EQ(last.tracks[0].detection.id, "1");
  EXPECT_NEAR(last.tracks[0].velocity.x, 60.0, 5.0);
  EXPECT_FALSE(last.tracks[0].coasting);

  const View & view = views.back();
  EXPECT_EQ(view.target_id, 1);
  EXPECT_GT(view.zoom, 1.5);
  EXPECT_GT(view.pan, 0.0);  // the target is right of centre ...
  EXPECT_LT(view.tilt, 0.0);  // ... and above it

  const auto transform = tf_buffer.lookupTransform(
    "camera_optical_frame", "follow_optical_frame", tf2::TimePointZero);
  // Pan about y, then tilt about the panned x: w = cos(pan / 2) cos(tilt / 2).
  EXPECT_NEAR(
    transform.transform.rotation.w, std::cos(view.pan / 2) * std::cos(view.tilt / 2), 0.01);

  ASSERT_TRUE(spin_until([&] {return !follow_images.empty();}, 2s));
  EXPECT_EQ(follow_images.back().width, 480u);
  EXPECT_EQ(follow_images.back().header.frame_id, "follow_optical_frame");
}
