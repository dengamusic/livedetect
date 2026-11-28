from std_msgs.msg import Header

from livedetect.types import Detection
from livedetect_ros.messages import detection_array, seconds


def test_detections_keep_box_label_and_score():
    header = Header(frame_id="camera")
    out = detection_array(header, [Detection(100.0, 50.0, 12.0, 8.0, 0.9, "drone")])
    assert out.header.frame_id == "camera"
    (d,) = out.detections
    assert (d.bbox.center.position.x, d.bbox.center.position.y) == (100.0, 50.0)
    assert (d.bbox.size_x, d.bbox.size_y) == (12.0, 8.0)
    assert d.results[0].hypothesis.class_id == "drone"
    assert abs(d.results[0].hypothesis.score - 0.9) < 1e-9
    assert d.id == ""


def test_empty_frame_gives_empty_array():
    assert detection_array(Header(), []).detections == []


def test_stamp_to_seconds():
    header = Header()
    header.stamp.sec, header.stamp.nanosec = 12, 500_000_000
    assert seconds(header.stamp) == 12.5
