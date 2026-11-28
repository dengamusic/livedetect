"""The whole graph: camera, detector, and the tracking components in one container.

    camera (Python) --image_raw, camera_info--> detector (Python) --detections--> tracker (C++)
        tracker --track_states--> follow (C++) --follow/view, follow/image, image_annotated, tf

The tracker and follow components share a process, so tracks pass between
them without a copy. A static transform puts the optical frame under
camera_link; follow publishes the tracking view's frame under the optical frame.

    ros2 launch livedetect_bringup livedetect.launch.py
    ros2 launch livedetect_bringup livedetect.launch.py source:=cv:clip.mp4 detector:=drone
    ros2 launch livedetect_bringup livedetect.launch.py camera:=false image:=/my/image_raw \\
        camera_info:=/my/camera_info
    ros2 launch livedetect_bringup livedetect.launch.py record:=true bag:=/bags/run1
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

RECORDED = [
    "/camera/image_raw",
    "/camera/camera_info",
    "/livedetect/detections",
    "/livedetect/tracks",
    "/livedetect/track_states",
    "/livedetect/follow/view",
    "/tf",
    "/tf_static",
]


def generate_launch_description() -> LaunchDescription:
    arg = LaunchConfiguration
    params = arg("params_file")
    sim_time = {"use_sim_time": ParameterValue(arg("use_sim_time"), value_type=bool)}
    image_topics = [("image", arg("image")), ("camera_info", arg("camera_info"))]

    arguments = [
        ("source", "synthetic", "camera input: synthetic, cv:<file or index>, rtsp://..., gst:..."),
        ("detector", "motion", "motion (no model), drone (YOLOv5s ONNX), ssdlite, fasterrcnn"),
        ("camera", "true", "start the camera node; false to use image topics that already exist"),
        ("run_detector", "true", "start the detector; false to feed recorded detections"),
        ("image", "/camera/image_raw", "the image topic to run on"),
        ("camera_info", "/camera/camera_info", "its camera info"),
        ("params_file", PathJoinSubstitution(
            [FindPackageShare("livedetect_bringup"), "config", "livedetect.yaml"]),
            "parameters of every node"),
        ("use_sim_time", "false", "true when replaying a bag with --clock"),
        ("record", "false", "record the run with rosbag2"),
        ("bag", "livedetect_bag", "where to record it"),
    ]  # fmt: skip

    return LaunchDescription([
        *[DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in arguments],
        # REP 103/105: x forward in camera_link, z forward in the optical frame.
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="camera_optical_tf",
            arguments=[
                "--frame-id", "camera_link", "--child-frame-id", "camera_optical_frame",
                "--roll", "-1.5707963", "--yaw", "-1.5707963",
            ],
            parameters=[sim_time],
        ),
        Node(
            package="livedetect_ros", executable="camera", name="camera", namespace="camera",
            parameters=[params, {"source": arg("source")}, sim_time],
            remappings=[("image_raw", arg("image")), ("camera_info", arg("camera_info"))],
            condition=IfCondition(arg("camera")),
        ),
        Node(
            package="livedetect_ros", executable="detector", name="detector",
            namespace="livedetect",
            parameters=[params, {"detector": arg("detector")}, sim_time],
            remappings=[("image", arg("image"))],
            condition=IfCondition(arg("run_detector")),
        ),
        ComposableNodeContainer(
            package="rclcpp_components", executable="component_container",
            name="tracking_container", namespace="livedetect",
            parameters=[sim_time],
            composable_node_descriptions=[
                ComposableNode(
                    package="livedetect_tracking", plugin="livedetect_tracking::TrackerNode",
                    name="tracker", namespace="livedetect",
                    parameters=[params, sim_time],
                    extra_arguments=[{"use_intra_process_comms": True}],
                ),
                ComposableNode(
                    package="livedetect_tracking", plugin="livedetect_tracking::FollowNode",
                    name="follow", namespace="livedetect",
                    parameters=[params, sim_time],
                    remappings=image_topics,
                    extra_arguments=[{"use_intra_process_comms": True}],
                ),
            ],
            output="screen",
        ),
        ExecuteProcess(
            cmd=["ros2", "bag", "record", "--storage", "mcap",
                 "--storage-preset-profile", "zstd_fast", "-o", arg("bag"), "--topics", *RECORDED],
            condition=IfCondition(arg("record")),
            output="screen",
        ),
    ])  # fmt: skip
