"""Camera node: frames from any livedetect source, published as images.

Publishes   image_raw     sensor_msgs/Image, bgr8, stamped when the frame was read
            camera_info   sensor_msgs/CameraInfo, same stamp: a pinhole model
                          from the horizontal field of view (no distortion)

Parameters  source              what `python -m livedetect --source` takes:
                                synthetic, cv:clip.mp4, rtsp://..., gst:<pipeline>
            frame_id            the camera's optical frame
            horizontal_fov_deg  for camera_info; the clips are not calibrated

A source that fails or ends is closed and opened again, at once if it had been
delivering frames (which is also what makes a clip loop), otherwise with
exponential backoff, as in livedetect's own capture thread.
"""

from __future__ import annotations

import math
import threading

import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

from livedetect.sources import EndOfStream, make_source

BACKOFF_MIN_S = 0.5
BACKOFF_MAX_S = 8.0
FIXED = ParameterDescriptor(read_only=True)


def pinhole_info(header: Header, width: int, height: int, hfov_deg: float) -> CameraInfo:
    """An ideal pinhole camera with this horizontal field of view, centred principal point."""
    f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    cx, cy = width / 2, height / 2
    return CameraInfo(
        header=header,
        width=width,
        height=height,
        distortion_model="plumb_bob",
        d=[0.0] * 5,
        k=[f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0],
        r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p=[f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
    )


class CameraNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("camera", **kwargs)
        spec = self.declare_parameter("source", "synthetic", FIXED).value
        self._frame_id = self.declare_parameter("frame_id", "camera_optical_frame", FIXED).value
        self._hfov_deg = self.declare_parameter("horizontal_fov_deg", 60.0, FIXED).value
        self._source = make_source(spec)
        self._bridge = CvBridge()
        # Best effort, shallow: what camera drivers use. A late frame is worth
        # less than the next one.
        self._image_pub = self.create_publisher(Image, "image_raw", qos_profile_sensor_data)
        self._info_pub = self.create_publisher(CameraInfo, "camera_info", qos_profile_sensor_data)
        self._stop = threading.Event()
        # The source blocks in read() and paces itself, so it gets its own
        # thread instead of a timer on the executor.
        self._thread = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        self._thread.start()
        self.get_logger().info(f"publishing {spec} on {self._image_pub.topic_name}")

    def destroy_node(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        super().destroy_node()

    def _capture_loop(self) -> None:
        backoff = BACKOFF_MIN_S
        while not self._stop.is_set():
            if self._run_connection():
                backoff = BACKOFF_MIN_S
            else:
                self._stop.wait(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX_S)

    def _run_connection(self) -> int:
        """Open the source and publish until it fails. Returns how many frames arrived."""
        delivered = 0
        try:
            self._source.open()
            while not self._stop.is_set():
                image = self._source.read()
                header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self._frame_id)
                self._image_pub.publish(
                    self._bridge.cv2_to_imgmsg(image, encoding="bgr8", header=header)
                )
                height, width = image.shape[:2]
                self._info_pub.publish(pinhole_info(header, width, height, self._hfov_deg))
                delivered += 1
        except EndOfStream:
            pass
        except Exception as exc:
            if self.context.ok():  # not just the publisher going away at shutdown
                self.get_logger().warning(f"source failed: {exc}", throttle_duration_sec=10.0)
        finally:
            self._source.close()
        return delivered


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
