"""Launch the RH56E2 RS485 node, optionally with RViz showing the live hand.

ros2 launch inspire_rh56e2_ros hand.launch.py                      # real hand on /dev/ttyUSB0
ros2 launch inspire_rh56e2_ros hand.launch.py fake:=true rviz:=true # simulated hand + RViz
ros2 launch inspire_rh56e2_ros hand.launch.py rviz:=true sliders:=true allow_unverified:=true  # live sliders
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# repository root: env LDHD_ROOT, else found from this file (colcon --symlink-install keeps the link to the source tree)
PROJECT = os.environ.get("LDHD_ROOT") or str(__import__("pathlib").Path(os.path.realpath(__file__)).parents[5])


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    project = lc("project_root")
    params = {
        "config": lc("config") or os.path.join(project, "REAL_WORLD/inspire_rh56e2_driver/config/rh56e2_driver.json"),
        "port": lc("port"),
        "fake": lc("fake").lower() == "true",
        "allow_unverified": lc("allow_unverified").lower() == "true",
        "rate_hz": float(lc("rate_hz")),
    }
    actions = [Node(package="inspire_rh56e2_ros", executable="hand_node", name="rh56e2",
                    output="screen", parameters=[params])]
    if lc("rviz").lower() == "true":
        asset = os.path.join(project, "INSPIRE/assets/inspire_hand")
        with open(os.path.join(asset, "inspire_hand_right.urdf"), encoding="utf-8") as fh:
            urdf = fh.read().replace('filename="meshes/', f'filename="file://{asset}/meshes/')
        actions += [
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": urdf}],
                 remappings=[("/joint_states", "/rh56e2/urdf_joint_states")]),
            Node(package="rviz2", executable="rviz2",
                 arguments=["-d", os.path.join(get_package_share_directory("inspire_rh56e2_ros"),
                                               "rviz", "inspire_hand.rviz")]),
        ]
    if lc("sliders").lower() == "true":
        actions.append(Node(package="inspire_rh56e2_ros", executable="slider_gui", output="screen",
                            arguments=["--config", params["config"], "--max-closure", lc("max_closure")]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("project_root", default_value=PROJECT),
        DeclareLaunchArgument("config", default_value=""),
        DeclareLaunchArgument("port", default_value=""),
        DeclareLaunchArgument("fake", default_value="false"),
        DeclareLaunchArgument("allow_unverified", default_value="false"),
        DeclareLaunchArgument("rate_hz", default_value="50.0"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("sliders", default_value="false"),
        DeclareLaunchArgument("max_closure", default_value="0.7"),
        OpaqueFunction(function=_setup),
    ])
