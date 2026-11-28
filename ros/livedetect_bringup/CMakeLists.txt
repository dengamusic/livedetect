cmake_minimum_required(VERSION 3.8)
project(livedetect_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config bags DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # The whole graph on the generated scene: every node up, tracks, view, tf, images.
  add_launch_test(test/test_graph.launch.py TIMEOUT 120)
  # The recorded sample run played back into the tracking components.
  add_launch_test(test/test_replay.launch.py TIMEOUT 120)
endif()

ament_package()
