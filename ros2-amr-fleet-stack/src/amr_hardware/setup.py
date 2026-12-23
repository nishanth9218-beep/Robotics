from glob import glob
import os
from setuptools import find_packages, setup

package_name = "amr_hardware"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AMR Fleet Engineering",
    maintainer_email="robotics@amr-fleet.local",
    description="Jetson Orin Nano + micro-ROS physical rover bringup.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "hardware_health_node = amr_hardware.hardware_health_node:main",
            "generic_serial_bridge_node = amr_hardware.generic_serial_bridge_node:main",
            "mock_sensors_node = amr_hardware.mock_sensors_node:main",
        ],
    },
)
