# The livedetect ROS 2 graph on ROS 2 Jazzy. Build from the repository root:
#   docker compose -f ros/compose.yaml up --build
FROM ros:jazzy-ros-base AS deps

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Dependencies first, from the package manifests alone, so that editing the
# nodes does not reinstall them.
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY ros/install_deps.sh ros/
COPY ros/livedetect_interfaces/package.xml ros/livedetect_interfaces/
COPY ros/livedetect_tracking/package.xml ros/livedetect_tracking/
COPY ros/livedetect_ros/package.xml ros/livedetect_ros/
COPY ros/livedetect_bringup/package.xml ros/livedetect_bringup/
RUN ros/install_deps.sh

# Fetch the drone model at build time (pinned revision, checksum verified), so
# the container needs no network when it runs.
ENV LIVEDETECT_CACHE=/opt/livedetect-models
RUN python3 -m livedetect.models

# The workspace. `docker build --target deps` stops before it, for developing
# against a mounted checkout.
FROM deps
COPY assets ./assets
COPY ros ./ros
WORKDIR /ws
RUN . /opt/ros/$ROS_DISTRO/setup.sh \
    && colcon build --base-paths /app/ros --cmake-args -DCMAKE_BUILD_TYPE=Release \
       --event-handlers console_cohesion+

RUN useradd --create-home app && mkdir /bags && chown -R app /ws /app/ros /bags
USER app

ENTRYPOINT ["/app/ros/entrypoint.sh"]
CMD ["ros2", "launch", "livedetect_bringup", "livedetect.launch.py", \
     "source:=cv:/app/assets/drone_far.mp4", "detector:=drone"]
