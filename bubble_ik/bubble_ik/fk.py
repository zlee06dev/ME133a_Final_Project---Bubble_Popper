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

    return (np.eye(3)+ math.sin(angle) * K+ (1 - math.cos(angle)) * (K @ K))


def transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class BaxterFK:
    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()

        # map child to parent
        self.joints_by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
        
        # save it -- to fix over a minute computation method1
        self.chains = {}
        for side in ("left", "right"):
            link = f"{side}_gripper"
            chain = []
            while link != "base":
                joint = self.joints_by_child[link]
                origin = joint.find("origin")
                xyz = [0., 0., 0.] if origin is None else list(map(float, origin.get("xyz", "0 0 0").split()))
                rpy = [0., 0., 0.] if origin is None else list(map(float, origin.get("rpy", "0 0 0").split()))
                active = joint.get("type") in ("revolute", "continuous")
                axis = None
                if active:
                    axis = np.array(list(map(float, joint.find("axis").get("xyz").split())))
                    axis /= np.linalg.norm(axis)
                chain.append((joint.get("name"), transform(rpy_matrix(*rpy), xyz), axis))
                link = joint.find("parent").get("link")
            self.chains[side] = list(reversed(chain))

    def calculate_with_jacobian(self, side, joint_angles):
        T = np.eye(4)
        axes = []
        origins = []
        names = []
        for name, shift, axis in self.chains[side]:
            T = T @ shift
            if axis is not None:
                origins.append(T[:3, 3].copy())
                axes.append(T[:3, :3] @ axis)
                names.append(name)
                T = T @ transform(axis_rotation(axis, joint_angles[name]),[0, 0, 0])
        p = T[:3, 3]
        Jv = np.cross(np.array(axes),p - np.array(origins)).T
        Jw = np.array(axes).T
        return T, Jv, Jw, names
        
    def calculate(self, side, joint_angles):
        return self.calculate_with_jacobian(side, joint_angles)[0]

