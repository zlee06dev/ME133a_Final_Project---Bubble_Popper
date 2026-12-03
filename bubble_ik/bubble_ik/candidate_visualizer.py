import os
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from ament_index_python.packages import get_package_share_directory

from .dual_ik import BaxterDualIK

START_Q = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0])
MOVE_SECONDS = 3.0
CYCLE_SECONDS = 5.0


class CandidateVisualizer(Node):

    def __init__(self):
        super().__init__("candidate_visualizer")

        urdf_path = os.path.join(
            get_package_share_directory("baxter_description"),
            "urdf", "baxter.urdf"
        )
        self.ik = BaxterDualIK(urdf_path)
        self.target = None
        self.radius = None
        # self.candidates = []
        # self.index = 0

        self.from_left = START_Q.copy()
        self.from_right = START_Q.copy()
        self.goal_left = START_Q.copy()
        self.goal_right = START_Q.copy()
        self.motion_start_ns = self.get_clock().now().nanoseconds

        self.arm_joint_names = [
            f"{side}_{name}"
            for side in ("left", "right")
            for name in self.ik.ik.JOINTS
        ]

        self.other_joint_names = []
        self.other_joint_positions = []
        root = ET.parse(urdf_path).getroot()
        for joint in root.findall("joint"):
            name = joint.get("name")
            if joint.get("type") not in ("revolute", "continuous", "prismatic"):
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

        self.publisher = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(
            MarkerArray, "/visualization_marker_array",
            self.bubble_callback, 10
        )
        self.create_timer(0.05, self.publish_state)
        # self.create_timer(CYCLE_SECONDS, self.next_candidate)
        self.get_logger().info("Waiting for bubble marker...")

    @staticmethod
    def smoothstep(t):
        return 10 * t**3 - 15 * t**4 + 6 * t**5

    def interpolated_q(self):
        elapsed = (
            self.get_clock().now().nanoseconds - self.motion_start_ns
        ) * 1e-9
        tau = float(np.clip(elapsed / MOVE_SECONDS, 0.0, 1.0))
        s = self.smoothstep(tau)
        return (
            self.from_left + s * (self.goal_left - self.from_left),
            self.from_right + s * (self.goal_right - self.from_right)
        )

    def bubble_callback(self, msg):
        sphere = next((
            m for m in msg.markers
            if m.type == Marker.SPHERE and m.ns == "target"
            and m.action == Marker.ADD
        ), None)
        if sphere is None:
            return
        if sphere.header.frame_id != "base":
            self.get_logger().warn("Bubble marker must use the 'base' frame")
            return

        center = np.array([
            sphere.pose.position.x,
            sphere.pose.position.y,
            sphere.pose.position.z
        ], dtype=float)
        radius = float(sphere.scale.x) / 2.0

        if not np.all(np.isfinite(center)) or not np.isfinite(radius) or radius <= 0:
            return
        if (self.target is not None
                and np.allclose(center, self.target, rtol=0, atol=1e-5)
                and abs(radius - self.radius) < 1e-5):
            return

        self.target = center.copy()
        self.radius = radius
        self.plan_candidates(center, radius)

    def plan_candidates(self, center, radius):
        q_left, q_right = self.interpolated_q()
        self.result = self.ik.solve(center, radius, q_left, q_right)
        # self.index = 0

        if self.result is None:
            self.from_left = q_left.copy()
            self.from_right = q_right.copy()
            self.goal_left = q_left.copy()
            self.goal_right = q_right.copy()
            self.motion_start_ns = self.get_clock().now().nanoseconds
            self.get_logger().warn("No dual-arm IK candidates found")
            return
        self.move_to_result()

        # self.get_logger().info(
        #     f"Found {len(self.candidates)} candidates (no ranking)"
        # )
        # self.move_to_candidate(0)

    def move_to_result(self):
        result = self.result
        q_left, q_right = self.interpolated_q()
        self.from_left = q_left.copy()
        self.from_right = q_right.copy()
        self.goal_left = result["q_left"].copy()
        self.goal_right = result["q_right"].copy()
        self.motion_start_ns = self.get_clock().now().nanoseconds

        self.get_logger().info(
            f"Result: "
            f"error={result['error']:.4f} m"
        )

    # def move_to_candidate(self, index):
    #     candidate = self.candidates[index]
    #     q_left, q_right = self.interpolated_q()
    #     self.from_left = q_left.copy()
    #     self.from_right = q_right.copy()
    #     self.goal_left = candidate["q_left"].copy()
    #     self.goal_right = candidate["q_right"].copy()
    #     self.motion_start_ns = self.get_clock().now().nanoseconds

    #     self.get_logger().info(
    #         f"Candidate {index + 1}/{len(self.candidates)}: "
    #         f"angle={candidate['angle_deg']:.0f} deg, "
    #         f"error={candidate['error']:.4f} m"
    #     )

    # def next_candidate(self):
    #     if len(self.candidates) <= 1:
    #         return
    #     self.index = (self.index + 1) % len(self.candidates)
    #     self.move_to_candidate(self.index)

    def publish_state(self):
        q_left, q_right = self.interpolated_q()

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.arm_joint_names + self.other_joint_names
        msg.position = (
            q_left.tolist() + q_right.tolist() + self.other_joint_positions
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
