"""Replay test: the recorded sample run, played back into the tracking components.

bags/drone_far_detections holds the camera info and detections of a real run
on drone_far.mp4 (see the README for how it was made). Played back with
replay.launch.py detect:=false, the C++ tracker and follow must find and lock
onto the drone again, with no model and no images.
"""

import os
import time
import unittest

import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from livedetect_interfaces.msg import TrackArray, View
from rclpy.qos import QoSProfile, ReliabilityPolicy

RELIABLE = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
SHARE = get_package_share_directory("livedetect_bringup")


@pytest.mark.launch_test
def generate_test_description():
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(SHARE, "launch", "replay.launch.py")),
            launch_arguments={
                "bag": os.path.join(SHARE, "bags", "drone_far_detections"),
                "detect": "false",
            }.items(),
        ),
        launch_testing.actions.ReadyToTest(),
    ])  # fmt: skip


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("replay_probe")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_the_drone_is_tracked_and_followed_again(self):
        states, views = [], []
        self.node.create_subscription(
            TrackArray, "/livedetect/track_states", states.append, RELIABLE
        )
        self.node.create_subscription(View, "/livedetect/follow/view", views.append, RELIABLE)

        def locked():
            return any(
                t.hits >= 10 and t.detection.results[0].hypothesis.class_id == "drone"
                for m in states
                for t in m.tracks
            ) and any(v.target_id > 0 and v.zoom > 2.0 for v in views)

        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not locked():
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertTrue(locked(), f"{len(states)} track messages, {len(views)} views")


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_every_process_exits_cleanly(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
