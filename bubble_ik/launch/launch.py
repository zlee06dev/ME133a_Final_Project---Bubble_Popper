import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory("bubble_ik")

    urdf_path = os.path.join(
        get_package_share_directory("baxter_description"),
        "urdf",
        "baxter.urdf",
    )

    with open(urdf_path, "r") as f:
        robot_description = f.read()

    rviz_config = os.path.join(pkg_dir, "rviz", "visualize.rviz")

    return LaunchDescription([
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", rviz_config],
        ),
        Node(
            package="bubble_ik",
            executable="candidate_visualizer",
        ),
        Node(
            package="bubble_ik",
            executable="bubble",
        ),
    ])
