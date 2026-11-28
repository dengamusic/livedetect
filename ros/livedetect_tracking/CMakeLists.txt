cmake_minimum_required(VERSION 3.8)
project(livedetect_tracking)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(livedetect_interfaces REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(vision_msgs REQUIRED)

# The algorithms, without ROS: what the unit tests link against.
add_library(tracking_core STATIC src/tracker.cpp src/follower.cpp src/render.cpp)
set_target_properties(tracking_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tracking_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(tracking_core PUBLIC opencv_core opencv_imgproc)

# The two nodes, as components: loaded into one container by the launch file,
# where tracks pass from one to the other without a copy.
add_library(tracking_components SHARED src/tracker_node.cpp src/follow_node.cpp)
target_link_libraries(tracking_components
  tracking_core
  cv_bridge::cv_bridge
  rclcpp::rclcpp
  rclcpp_components::component
  tf2::tf2
  tf2_ros::tf2_ros
  ${geometry_msgs_TARGETS}
  ${livedetect_interfaces_TARGETS}
  ${sensor_msgs_TARGETS}
  ${vision_msgs_TARGETS})
rclcpp_components_register_node(tracking_components
  PLUGIN "livedetect_tracking::TrackerNode" EXECUTABLE tracker_node)
rclcpp_components_register_node(tracking_components
  PLUGIN "livedetect_tracking::FollowNode" EXECUTABLE follow_node)

install(TARGETS tracking_core tracking_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_tracker test/test_tracker.cpp)
  target_link_libraries(test_tracker tracking_core)
  ament_add_gtest(test_follower test/test_follower.cpp)
  target_link_libraries(test_follower tracking_core)
  # Same detections through the Python tracker and this one: same tracks.
  ament_add_gtest(test_golden test/test_golden.cpp)
  target_link_libraries(test_golden tracking_core)
  target_compile_definitions(test_golden PRIVATE
    GOLDEN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/test/data/golden.txt")
  # The components over real topics, in one process, loaded by class name as
  # component_container loads them (so not linked to the library). In a ROS
  # domain of its own, so tests running at the same time cannot cross-talk.
  find_package(ament_cmake_ros REQUIRED)
  find_package(class_loader REQUIRED)
  ament_add_ros_isolated_gtest(test_components test/test_components.cpp TIMEOUT 60)
  target_link_libraries(test_components
    class_loader::class_loader
    rclcpp::rclcpp
    rclcpp_components::component
    tf2_ros::tf2_ros
    ${livedetect_interfaces_TARGETS}
    ${sensor_msgs_TARGETS}
    ${vision_msgs_TARGETS})
  target_compile_definitions(test_components PRIVATE
    COMPONENTS_LIBRARY="$<TARGET_FILE:tracking_components>")
  add_dependencies(test_components tracking_components)
endif()

ament_package()
