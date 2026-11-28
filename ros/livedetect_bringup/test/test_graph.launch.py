"""Smoke test of the whole graph: launch it on the generated scene and watch it work.

The motion detector needs no model, so this runs anywhere the packages build.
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
from livedetect_interfaces.msg import View
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection2DArray

RELIABLE = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)


@pytest.mark.launch_test
def generate_test_description():
    graph = os.path.join(
        get_package_share_directory("livedetect_bringup"), "launch", "livedetect.launch.py"
    )
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(graph),
            launch_arguments={"source": "synthetic", "detector": "motion"}.items(),
        ),
        launch_testing.actions.ReadyToTest(),
    ])  # fmt: skip


class TestGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("graph_probe")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin_until(self, predicate, timeout=30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if predicate():
                return True
        return False

    def test_every_node_is_up(self):
        expected = {
            "/camera/camera",
            "/livedetect/detector",
            "/livedetect/tracker",
            "/livedetect/follow",
            "/livedetect/tracking_container",
        }

        def names():
            return {
                ns.rstrip("/") + "/" + name
                for name, ns in self.node.get_node_names_and_namespaces()
            }

        self.assertTrue(self.spin_until(lambda: expected <= names()), names())

    def test_targets_are_tracked_followed_and_drawn(self):
        tracks, views, pictures = [], [], []
        self.node.create_subscription(
            Detection2DArray, "/livedetect/tracks", tracks.append, RELIABLE
        )
        self.node.create_subscription(View, "/livedetect/follow/view", views.append, RELIABLE)
        self.node.create_subscription(
            Image, "/livedetect/follow/image", pictures.append, qos_profile_sensor_data
        )
        buffer = Buffer()
        TransformListener(buffer, self.node)

        # The motion detector learns the background for a second, and a track
        # needs three detections; the view locks on once there is one.
        self.assertTrue(
            self.spin_until(lambda: any(v.target_id > 0 for v in views) and pictures),
            f"{len(tracks)} track messages, {len(views)} views, {len(pictures)} pictures",
        )
        with_tracks = [m for m in tracks if m.detections]
        self.assertTrue(with_tracks)
        self.assertTrue(all(d.id.isdigit() for m in with_tracks for d in m.detections))
        self.assertEqual(pictures[-1].width, 480)
        self.assertEqual(pictures[-1].header.frame_id, "follow_optical_frame")
        # The tracking view's frame hangs under the camera's, through the static
        # optical transform and the dynamic pan and tilt.
        self.assertTrue(
            self.spin_until(
                lambda: buffer.can_transform(
                    "camera_link", "follow_optical_frame", rclpy.time.Time()
                ),
                timeout=5.0,
            )
        )


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_every_process_exits_cleanly(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
