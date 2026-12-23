from glob import glob
import os
from setuptools import find_packages, setup

package_name = "amr_localization"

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
    description="EKF sensor fusion, LiDAR odometry, SLAM Toolbox, and AMCL configs.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "lidar_odometry_node = amr_localization.lidar_odometry_node:main",
            "ekf_monitor_node = amr_localization.ekf_monitor_node:main",
        ],
    },
)
