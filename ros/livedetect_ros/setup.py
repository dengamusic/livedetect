from setuptools import setup

package_name = "livedetect_ros"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="Nick Deng",
    maintainer_email="nanxingnick.deng@tum.de",
    description="Python nodes: camera, detector and a latency probe",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera = livedetect_ros.camera_node:main",
            "detector = livedetect_ros.detector_node:main",
            "latency = livedetect_ros.latency_node:main",
        ],
    },
)
