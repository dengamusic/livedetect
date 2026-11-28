"""Detector node: livedetect's detectors on an image topic.

Subscribes  image             sensor_msgs/Image
Publishes   detections        vision_msgs/Detection2DArray, with the image's header

Parameters  detector          drone | motion | ssdlite | fasterrcnn (fixed at start)
            score_threshold   minimum detection score (fixed at start)
            tiles             e.g. "3x2": also run the network on a grid of tiles;
                              can be changed while the node runs
            threads           CPU threads for the drone network; 0 lets onnxruntime
                              take every core, which starves the other nodes

The node calls the same `Detector.detect(image)` as the HTTP service. Tracking
and steering happen downstream, in the C++ components of livedetect_tracking.
"""

from __future__ import annotations

import time

import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from livedetect.detectors import TiledDetector, make_detector, parse_grid
from livedetect_ros.messages import detection_array

FIXED = ParameterDescriptor(read_only=True)

# Video in: best effort, and only the newest frame. While the detector works on
# one frame, newer ones replace each other, so the next call gets the newest:
# frames are dropped, never queued, as in livedetect's own pipeline.
IMAGE_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
)
# Detections out: small, and the tracker needs every one: reliable.
DETECTIONS_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE
)


class DetectorNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("detector", **kwargs)
        name = self.declare_parameter("detector", "drone", FIXED).value
        score = self.declare_parameter("score_threshold", 0.4, FIXED).value
        tiles = parse_grid(self.declare_parameter("tiles", "1x1").value)
        threads = self.declare_parameter("threads", 0, FIXED).value
        self._detector = make_detector(name, score, tiles, threads)
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self._bridge = CvBridge()
        self._publisher = self.create_publisher(Detection2DArray, "detections", DETECTIONS_QOS)
        self.create_subscription(Image, "image", self._on_image, IMAGE_QOS)
        self.get_logger().info(f"detector {name}, tiles {tiles[0]}x{tiles[1]}, threads {threads}")

    def _on_image(self, msg: Image) -> None:
        image = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        started = time.monotonic()
        try:
            detections = self._detector.detect(image)
        except Exception as exc:  # one bad frame must not stop the node
            self.get_logger().error(f"detector failed: {exc}", throttle_duration_sec=5.0)
            return
        elapsed_ms = (time.monotonic() - started) * 1e3
        # The image's header goes on: the tracker runs on the capture time, and
        # the follow component finds the image again by its stamp.
        self._publisher.publish(detection_array(msg.header, detections))
        self.get_logger().info(
            f"{elapsed_ms:.0f} ms, {len(detections)} detections", throttle_duration_sec=5.0
        )

    def _on_set_parameters(self, params: list[Parameter]) -> SetParametersResult:
        for param in params:
            if param.name != "tiles":
                continue
            if not isinstance(self._detector, TiledDetector):
                return SetParametersResult(successful=False, reason="this detector cannot be tiled")
            try:
                grid = parse_grid(param.value)
            except Exception as exc:
                return SetParametersResult(successful=False, reason=str(exc))
            self._detector.grid = grid  # read once per frame by TiledDetector
            self.get_logger().info(f"tiles {grid[0]}x{grid[1]}")
        return SetParametersResult(successful=True)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
