"""Replay a recorded run through the graph, on the bag's clock.

    ros2 launch livedetect_bringup replay.launch.py bag:=/bags/run1 detector:=drone
        Plays the recorded camera; the detector, tracker and follow run again.

    ros2 launch livedetect_bringup replay.launch.py bag:=<share>/bags/drone_far_detections \\
        detect:=false
        Plays recorded detections into the tracker and follow components: no
        model, no images, the same input every time.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

CAMERA = ["/camera/image_raw", "/camera/camera_info"]
DETECTIONS = ["/camera/camera_info", "/livedetect/detections"]


def generate_launch_description() -> LaunchDescription:
    arg = LaunchConfiguration
    play = ["ros2", "bag", "play", arg("bag"), "--clock", "--rate", arg("rate"), "--topics"]
    graph = PathJoinSubstitution(
        [FindPackageShare("livedetect_bringup"), "launch", "livedetect.launch.py"]
    )
    return LaunchDescription([
        DeclareLaunchArgument("bag", description="the bag to play"),
        DeclareLaunchArgument("rate", default_value="1.0", description="playback speed"),
        DeclareLaunchArgument(
            "detect", default_value="true",
            description="true: replay the camera and detect again; false: replay the detections",
        ),
        DeclareLaunchArgument("detector", default_value="drone", description="when detect:=true"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(graph),
            launch_arguments={
                "camera": "false",
                "run_detector": arg("detect"),
                "detector": arg("detector"),
                "use_sim_time": "true",
            }.items(),
        ),
        ExecuteProcess(
            cmd=[*play, *CAMERA], condition=IfCondition(arg("detect")), output="screen"
        ),
        ExecuteProcess(
            cmd=[*play, *DETECTIONS], condition=UnlessCondition(arg("detect")), output="screen"
        ),
    ])  # fmt: skip
