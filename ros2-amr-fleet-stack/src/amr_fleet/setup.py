from glob import glob
import os
from setuptools import find_packages, setup

package_name = "amr_fleet"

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
    description="Multi-AMR warehouse fleet task scheduler and dispatcher.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "fleet_manager_node = amr_fleet.fleet_manager_node:main",
            "dispatch_cli = amr_fleet.dispatch_cli:main",
            "apriltag_docking_node = amr_fleet.apriltag_docking_node:main",
        ],
    },
)
