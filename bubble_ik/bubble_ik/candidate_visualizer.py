
import os
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from ament_index_python.packages import get_package_share_directory

from .ik import BaxterIK


class CandidateVisualizer(Node):

    def __init__(self):
        super().__init__("candidate_visualizer")

        urdf_path = os.path.join(
            get_package_share_directory("baxter_description"),
            "urdf",
            "baxter.urdf"
        )

        self.ik = BaxterIK(urdf_path)

        self.q_current = np.array([
            0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0
        ])

        q_reference = self.q_current + np.array([
            0.2, 0.1, -0.15, 0.1, 0.05, -0.1, 0.15
        ])

        self.target = self.ik.position(
            "left", q_reference
        )

        self.candidates = self.ik.solve_candidates(
            "left",
            self.target,
            self.q_current,
            num_attempts=80,
            max_solutions=6
        )

        if not self.candidates:
            raise RuntimeError("No IK candidates found")

        self.get_logger().info(
            f"Found {len(self.candidates)} candidates"
        )
        self.get_logger().info(
            f"Target: {np.round(self.target, 4)}"
        )

        for i, c in enumerate(self.candidates):
            self.get_logger().info(
                f"Candidate {i + 1}: "
                f"q={np.round(c['q'], 3)}, "
                f"error={c['error']:.5f}"
            )

        self.arm_joint_names = [
            f"{side}_{name}"
            for side in ("left", "right")
            for name in self.ik.JOINTS
        ]

        self.other_joint_names = []
        self.other_joint_positions = []

        root = ET.parse(urdf_path).getroot()

        for joint in root.findall("joint"):
            name = joint.get("name")

            if joint.get("type") not in (
                "revolute", "continuous", "prismatic"
            ):
                continue

            if name in self.arm_joint_names:
                continue

            angle = 0.0
            limit = joint.find("limit")

            if limit is not None:
                low = float(limit.get("lower", "-inf"))
                high = float(limit.get("upper", "inf"))
                angle = float(np.clip(0.0, low, high))

            self.other_joint_names.append(name)
            self.other_joint_positions.append(angle)

        self.publisher = self.create_publisher(
            JointState, "/joint_states", 10
        )

        self.index = 0

        self.publish_timer = self.create_timer(
            0.05, self.publish_state
        )

        self.switch_timer = self.create_timer(
            5.0, self.next_candidate
        )

        self.show_candidate()

    def show_candidate(self):
        c = self.candidates[self.index]

        self.get_logger().info(
            f"Showing candidate {self.index + 1}/"
            f"{len(self.candidates)}"
        )

    def next_candidate(self):
        self.index = (
            self.index + 1
        ) % len(self.candidates)

        self.show_candidate()

    def publish_state(self):
        q_left = self.candidates[self.index]["q"]
        q_right = self.q_current

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.name = (
            self.arm_joint_names
            + self.other_joint_names
        )

        msg.position = (
            q_left.tolist()
            + q_right.tolist()
            + self.other_joint_positions
        )

        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    node = None

    try:
        node = CandidateVisualizer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
