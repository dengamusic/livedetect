"""livedetect's detections as standard ROS messages: vision_msgs/Detection2DArray."""

from __future__ import annotations

from collections.abc import Iterable

from builtin_interfaces.msg import Time
from std_msgs.msg import Header
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from livedetect.types import Detection


def detection_array(header: Header, detections: Iterable[Detection]) -> Detection2DArray:
    """What the detector found in one frame. Ids are empty: detections have none."""
    return Detection2DArray(
        header=header,
        detections=[
            _detection2d(header, d.cx, d.cy, d.w, d.h, d.label, d.score) for d in detections
        ],
    )


def _detection2d(
    header: Header, cx: float, cy: float, w: float, h: float, label: str, score: float, id: str = ""
) -> Detection2D:
    out = Detection2D(header=header, id=id)
    out.bbox.center.position.x = float(cx)  # box centre and size in image pixels
    out.bbox.center.position.y = float(cy)
    out.bbox.size_x = float(w)
    out.bbox.size_y = float(h)
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id = label
    hypothesis.hypothesis.score = float(score)
    out.results.append(hypothesis)
    return out


def seconds(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9
