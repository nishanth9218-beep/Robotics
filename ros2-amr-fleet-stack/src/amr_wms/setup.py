from glob import glob
import os
from setuptools import find_packages, setup

package_name = "amr_wms"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "web"), glob("amr_wms/web/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AMR Fleet Engineering",
    maintainer_email="robotics@amr-fleet.local",
    description="Browser-based WMS order dashboard for ROS 2 AMR fleet.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "wms_server = amr_wms.wms_server:main",
        ],
    },
)
