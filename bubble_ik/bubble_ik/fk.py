import math
import xml.etree.ElementTree as ET

import numpy as np


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    Rx = np.array([
        [1, 0, 0],
        [0, cr, -sr],
        [0, sr, cr]
    ])

    Ry = np.array([
        [cp, 0, sp],
        [0, 1, 0],
        [-sp, 0, cp]
    ])

    Rz = np.array([
        [cy, -sy, 0],
        [sy, cy, 0],
        [0, 0, 1]
    ])

    return Rz @ Ry @ Rx


# Rotation about an arbitrary joint axis.
def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)

    x, y, z = axis

    K = np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0]
    ])

    return (
        np.eye(3)
        + math.sin(angle) * K
        + (1 - math.cos(angle)) * (K @ K)
    )


def transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class BaxterFK:
    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()

        # map child to parent
        self.joints_by_child = {
            joint.find("child").get("link"): joint
            for joint in root.findall("joint")
        }

    def calculate(self, side, joint_angles):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")

        link = f"{side}_gripper"
        chain = []

        while link != "base":
            if link not in self.joints_by_child:
                raise ValueError(
                    f"Cannot find joint connecting {link}"
                )

            joint = self.joints_by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")

        T = np.eye(4)

        for joint in reversed(chain):
            origin = joint.find("origin")

            if origin is None:
                xyz = [0.0, 0.0, 0.0]
                rpy = [0.0, 0.0, 0.0]
            else:
                xyz = [
                    float(v) for v in
                    origin.get("xyz", "0 0 0").split()
                ]
                rpy = [
                    float(v) for v in
                    origin.get("rpy", "0 0 0").split()
                ]

            T = T @ transform(rpy_matrix(*rpy), xyz)

            if joint.get("type") in ("revolute", "continuous"):
                name = joint.get("name")
                q = joint_angles[name]

                axis = [
                    float(v) for v in
                    joint.find("axis").get("xyz").split()
                ]

                T = T @ transform(
                    axis_rotation(axis, q),
                    [0, 0, 0]
                )

        return T

