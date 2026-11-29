from glob import glob
from setuptools import setup

setup(
    name="inspire_rh56e2_ros",
    version="0.1.0",
    packages=["inspire_rh56e2_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/inspire_rh56e2_ros"]),
        ("share/inspire_rh56e2_ros", ["package.xml"]),
        ("share/inspire_rh56e2_ros/launch", glob("launch/*.py")),
        ("share/inspire_rh56e2_ros/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["hand_node = inspire_rh56e2_ros.hand_node:main",
                                      "slider_gui = inspire_rh56e2_ros.slider_gui:main",
                                      "grasp_node = inspire_rh56e2_ros.grasp_node:main",
                                      "grasp_gui = inspire_rh56e2_ros.grasp_gui:main"]},
)
