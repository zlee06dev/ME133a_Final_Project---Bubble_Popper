import os, sys, argparse, time, math
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'baxter', 'baxter_description', 'urdf', 'baxter.urdf')

START = {'s0': 0.0, 's1': -0.5, 'e0': 0.0, 'e1': 0.8, 'w0': 0.0, 'w1': 0.4, 'w2': 0.0}
RANGE = {
    's0': (-1.4,  1.4),
    's1': (-2.1,  0.0),
    'e0': (-1.0,  1.1),
    'e1': ( 0.3,  2.2),
    'w0': (-0.3,  0.3),
    'w1': (0.0,  1.1),
    'w2': (-0.5,  0.5),
}
TIME = 4.0


def load_limits(urdf_path):
    root = ET.parse(urdf_path).getroot()
    limits = {}
    for joint in root.findall("joint"):
        if joint.get("type") not in ("revolute", "continuous"):
            continue
        name = joint.get("name")
        lim = joint.find("limit")
        if lim is not None:
            limits[name] = (float(lim.get("lower")), float(lim.get("upper")))
    return limits


class SweepNode(Node):
    def __init__(self, limits, speed, only_joint):
        super().__init__('sweep_joints')
        self.pub = self.create_publisher(JointState, '/joint_states', 10)

        self.arm_joints = [f"{side}_{j}" for side in ("left", "right")
                           for j in ("s0", "s1", "e0", "e1", "w0", "w1", "w2")]
        self.other_joints = []
        self.other_positions = []
        for name, (lo, hi) in limits.items():
            if name not in self.arm_joints:
                self.other_joints.append(name)
                self.other_positions.append(float(max(lo, min(0.0, hi))))
        self.limits = limits
        self.speed = speed
        self.sweep_list = []
        for j in ("s0", "s1", "e0", "e1", "w0", "w1", "w2"):
            if only_joint and j not in only_joint and f"left_{j}" not in only_joint and f"right_{j}" not in only_joint:
                continue
            self.sweep_list.append(j)

        self.joint_idx = 0
        self.phase_start = time.monotonic()
        self.duration = TIME / speed
        self.pause = 0.5 / speed
        self.get_logger().info(f"Sweeping {len(self.sweep_list)} joints, "
                               f"{self.duration:.1f}s each")
        self.print_current()
        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.tick)

    def print_current(self):
        if self.joint_idx >= len(self.sweep_list):
            return
        j = self.sweep_list[self.joint_idx]
        lo, hi = RANGE[j]
        self.get_logger().info(
            f"[{self.joint_idx+1}/{len(self.sweep_list)}] {j}: "
            f"[{math.degrees(lo):.0f}, {math.degrees(hi):.0f}] deg  "
            f"range={math.degrees(hi - lo):.0f} deg")

    def tick(self):
        if self.joint_idx >= len(self.sweep_list):
            self.get_logger().info("Done — all joints swept.")
            self.timer.cancel()
            return

        j = self.sweep_list[self.joint_idx]
        elapsed = time.monotonic() - self.phase_start
        cycle = self.duration + self.pause
        if elapsed >= cycle:
            self.joint_idx += 1
            self.phase_start = time.monotonic()
            self.print_current()
            return
        if elapsed < self.duration:
            t = elapsed / self.duration
            s = 0.5 - 0.5 * math.cos(2 * math.pi * t)
        else:
            s = 0.0

        positions = {}
        for name in self.arm_joints:
            short = name.split('_', 1)[1]
            positions[name] = START.get(short, 0.0)

        lo, hi = RANGE[j]
        for side in ("left", "right"):
            positions[f"{side}_{j}"] = lo + s * (hi - lo)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.arm_joints + self.other_joints
        msg.position = ([positions[n] for n in self.arm_joints] + self.other_positions)
        self.pub.publish(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--joint', type=str, default=None, help='e.g. "s0" or "left_e1"')
    args = parser.parse_args()

    urdf = os.path.abspath(URDF)
    if not os.path.exists(urdf):
        print(f"URDF not found: {urdf}")
        sys.exit(1)

    limits = load_limits(urdf)
    rclpy.init()
    node = SweepNode(limits, args.speed, args.joint)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
