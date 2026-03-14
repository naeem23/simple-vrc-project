from setuptools import setup
import os
from glob import glob

package_name = "simple_voice_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        # ROS 2 package index marker
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        # package.xml
        ("share/" + package_name, ["package.xml"]),
        # Launch files
        (
            os.path.join("share", package_name, "launch"),
            glob("launch/*.py"),
        ),
        # Config files
        (
            os.path.join("share", package_name, "config"),
            glob("config/*.yaml"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="VRC Group 2 (simplified clone)",
    maintainer_email="m.naeem@stud.fra-uas.de",
    description="Simple voice-controlled TurtleBot3: single WAV → enhancement → safety → /cmd_vel",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "voice_pipeline_node = simple_voice_control.voice_pipeline_node:main",
            "confidence_checker  = simple_voice_control.confidence_checker:main",
            "command_validator   = simple_voice_control.command_validator:main",
        ],
    },
)
