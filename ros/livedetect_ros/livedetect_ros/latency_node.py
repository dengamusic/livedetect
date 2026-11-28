"""Latency probe: how often each stage publishes, and how old its output is on arrival.

    ros2 run livedetect_ros latency --ros-args -p duration_s:=60.0

Age is the arrival time here minus the header stamp, and every stage passes
on the stamp of the frame it worked on: the moment the camera node read it.
So the age of /livedetect/tracks is the whole way from camera to tracks,
including the wait for the detector. The nodes must share a clock, which they
do on one machine. Prints a Markdown table after `duration_s`, ignoring the
first `warmup_s`, and exits.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from livedetect_interfaces.msg import View
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from livedetect_ros.messages import seconds

RELIABLE = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
TOPICS = {
    "/camera/image_raw": (Image, qos_profile_sensor_data),
    "/livedetect/detections": (Detection2DArray, RELIABLE),
    "/livedetect/tracks": (Detection2DArray, RELIABLE),
    "/livedetect/follow/view": (View, RELIABLE),
    "/livedetect/follow/image": (Image, qos_profile_sensor_data),
}


class LatencyNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("latency", **kwargs)
        number = ParameterDescriptor(dynamic_typing=True)  # duration_s:=60 or 60.0
        self.duration_s = float(self.declare_parameter("duration_s", 30.0, number).value)
        self.warmup_s = float(self.declare_parameter("warmup_s", 5.0, number).value)
        topics = self.declare_parameter("topics", list(TOPICS)).value
        self.ages: dict[str, list[float]] = {topic: [] for topic in topics}
        self.started = time.monotonic()
        for topic in topics:
            msg_type, qos = TOPICS[topic]
            self.create_subscription(msg_type, topic, self._recorder(topic), qos)

    @property
    def finished(self) -> bool:
        return time.monotonic() - self.started >= self.warmup_s + self.duration_s

    def _recorder(self, topic: str):
        def record(msg) -> None:
            if time.monotonic() - self.started < self.warmup_s:
                return
            now = self.get_clock().now().nanoseconds * 1e-9
            self.ages[topic].append(now - seconds(msg.header.stamp))

        return record

    def table(self) -> str:
        lines = [
            f"Measured over {self.duration_s:.0f} s:",
            "",
            "| Topic | Messages | Rate (Hz) | Age p50 (ms) | Age p95 (ms) | Age max (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for topic, ages in self.ages.items():
            if not ages:
                lines.append(f"| `{topic}` | 0 | | | | |")
                continue
            ms = np.array(ages) * 1e3
            p50, p95 = np.percentile(ms, [50, 95])
            lines.append(
                f"| `{topic}` | {len(ms)} | {len(ms) / self.duration_s:.1f} "
                f"| {p50:.0f} | {p95:.0f} | {ms.max():.0f} |"
            )
        return "\n".join(lines)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LatencyNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        print(node.table(), flush=True)
    except KeyboardInterrupt:
        print(node.table(), flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
