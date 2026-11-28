"""The Python nodes in one process: they start, publish what they should, and talk.

Each test runs its nodes in one executor, on a ROS context of its own, so no
test sees another's topics.
"""

import math
import time
from pathlib import Path

import cv2
import pytest
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray

from livedetect.models import MODELS, cache_dir
from livedetect_ros.camera_node import CameraNode
from livedetect_ros.detector_node import DETECTIONS_QOS, DetectorNode

CLIP = Path(__file__).resolve().parents[3] / "assets" / "drone_far.mp4"
HAVE_MODEL = (cache_dir() / MODELS["drone"].filename).exists()


@pytest.fixture
def ros(request):
    """A fresh ROS context, an executor and a namespace of the test's own.

    colcon runs the packages' tests at the same time; the namespace keeps these
    topics apart from the others'. Every node added is destroyed afterwards.
    """
    context = rclpy.Context()
    rclpy.init(context=context)
    executor = SingleThreadedExecutor(context=context)
    namespace = "/" + request.node.name
    yield {"context": context, "namespace": namespace}, executor
    for node in executor.get_nodes():
        node.destroy_node()
    executor.shutdown()
    rclpy.try_shutdown(context=context)


def collect(node, topic, msg_type, qos):
    received = []
    node.create_subscription(msg_type, topic, received.append, qos)
    return received


def spin_until(executor, predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
        if predicate():
            return True
    return False


def test_camera_publishes_images_with_matching_camera_info(ros):
    scope, executor = ros
    camera = CameraNode(**scope, parameter_overrides=[Parameter("source", value="synthetic")])
    probe = rclpy.create_node("probe", **scope)
    images = collect(probe, "image_raw", Image, qos_profile_sensor_data)
    infos = collect(probe, "camera_info", CameraInfo, qos_profile_sensor_data)
    for node in (camera, probe):
        executor.add_node(node)

    assert spin_until(executor, lambda: len(images) >= 5 and len(infos) >= 5, timeout=10)
    image = images[-1]
    assert (image.width, image.height, image.encoding) == (640, 360, "bgr8")
    assert image.header.frame_id == "camera_optical_frame"
    assert image.header.stamp in [info.header.stamp for info in infos]
    # 60 degrees across 640 pixels: f = 320 / tan(30 degrees).
    assert infos[-1].k[0] == pytest.approx(320 / math.tan(math.radians(30)))
    assert (infos[-1].k[2], infos[-1].k[5]) == (320, 180)


def test_detector_finds_the_moving_objects_in_the_camera_stream(ros):
    scope, executor = ros
    camera = CameraNode(**scope, parameter_overrides=[Parameter("source", value="synthetic")])
    detector = DetectorNode(
        **scope,
        parameter_overrides=[Parameter("detector", value="motion")],
        cli_args=["--ros-args", "-r", "image:=image_raw"],
    )
    probe = rclpy.create_node("probe", **scope)
    detections = collect(probe, "detections", Detection2DArray, DETECTIONS_QOS)
    for node in (camera, detector, probe):
        executor.add_node(node)

    # The motion detector learns the background for a second before it reports anything.
    assert spin_until(executor, lambda: any(m.detections for m in detections), timeout=20)
    found = next(m for m in detections if m.detections)
    assert found.header.frame_id == "camera_optical_frame"
    assert found.detections[0].results[0].hypothesis.class_id == "moving"


def test_tiles_cannot_be_set_on_the_motion_detector(ros):
    scope, executor = ros
    detector = DetectorNode(**scope, parameter_overrides=[Parameter("detector", value="motion")])
    executor.add_node(detector)
    (result,) = detector.set_parameters([Parameter("tiles", value="3x2")])
    assert not result.successful


@pytest.mark.skipif(not (HAVE_MODEL and CLIP.exists()), reason="needs the drone model and clip")
def test_drone_detector_finds_the_drone_in_the_clip(ros):
    scope, executor = ros
    detector = DetectorNode(**scope, parameter_overrides=[Parameter("detector", value="drone")])
    probe = rclpy.create_node("probe", **scope)
    detections = collect(probe, "detections", Detection2DArray, DETECTIONS_QOS)
    publisher = probe.create_publisher(Image, "image", qos_profile_sensor_data)
    for node in (detector, probe):
        executor.add_node(node)
    assert spin_until(executor, lambda: publisher.get_subscription_count() > 0, timeout=5)

    bridge, capture = CvBridge(), cv2.VideoCapture(str(CLIP))
    for i in range(15):
        ok, image = capture.read()
        assert ok
        msg = bridge.cv2_to_imgmsg(image, encoding="bgr8")
        msg.header.stamp.sec, msg.header.stamp.nanosec = 1000, i * 33_000_000
        publisher.publish(msg)
        # One frame at a time, so none is dropped.
        assert spin_until(executor, lambda n=i: len(detections) > n, timeout=10)

    with_drone = [m for m in detections if m.detections]
    assert len(with_drone) >= 12
    assert {d.results[0].hypothesis.class_id for m in with_drone for d in m.detections} == {"drone"}
    # The header goes through unchanged: downstream finds the image by its stamp.
    assert [m.header.stamp.nanosec for m in detections] == [i * 33_000_000 for i in range(15)]
