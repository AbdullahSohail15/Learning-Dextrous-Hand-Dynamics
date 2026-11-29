"""Tactile grasp mode: grasp_node (owns the port) + RViz + grasp panel.

ros2 launch inspire_rh56e2_ros grasp.launch.py allow_unverified:=true            # real hand
ros2 launch inspire_rh56e2_ros grasp.launch.py fake:=true allow_unverified:=true  # simulated hand
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

# repository root: env LDHD_ROOT, else found from this file (colcon --symlink-install keeps the link to the source tree)
PROJECT = os.environ.get("LDHD_ROOT") or str(__import__("pathlib").Path(os.path.realpath(__file__)).parents[5])


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    gcfg = lc("grasp_config") or os.path.join(PROJECT, "REAL_WORLD/inspire_rh56e2_driver/config/rh56e2_grasp.json")
    actions = [Node(package="inspire_rh56e2_ros", executable="grasp_node", name="rh56e2_grasp", output="screen",
                    parameters=[{"grasp_config": gcfg, "port": lc("port"), "fake": lc("fake").lower() == "true",
                                 "allow_unverified": lc("allow_unverified").lower() == "true"}])]
    if lc("rviz").lower() == "true":
        asset = os.path.join(PROJECT, "INSPIRE/assets/inspire_hand")
        with open(os.path.join(asset, "inspire_hand_right.urdf"), encoding="utf-8") as fh:
            urdf = fh.read().replace('filename="meshes/', f'filename="file://{asset}/meshes/')
        actions += [
            Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": urdf}],
                 remappings=[("/joint_states", "/rh56e2/urdf_joint_states")]),
            Node(package="rviz2", executable="rviz2",
                 arguments=["-d", os.path.join(get_package_share_directory("inspire_rh56e2_ros"), "rviz", "inspire_hand.rviz")]),
        ]
    if lc("gui").lower() == "true":
        actions.append(Node(package="inspire_rh56e2_ros", executable="grasp_gui", output="screen"))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("grasp_config", default_value=""),
        DeclareLaunchArgument("port", default_value=""),
        DeclareLaunchArgument("fake", default_value="false"),
        DeclareLaunchArgument("allow_unverified", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("gui", default_value="true"),
        OpaqueFunction(function=_setup),
    ])
