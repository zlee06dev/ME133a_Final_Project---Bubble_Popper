
import xml.etree.ElementTree as ET

import numpy as np

from .fk import BaxterFK


class BaxterIK:

    JOINTS = ("s0", "s1", "e0", "e1", "w0", "w1", "w2")

    def __init__(self, urdf_path):
        self.fk = BaxterFK(urdf_path)

        root = ET.parse(urdf_path).getroot()
        self.limits = {}

        for side in ("left", "right"):
            limits = []

            for name in self.JOINTS:
                joint_name = f"{side}_{name}"
                joint = root.find(f"joint[@name='{joint_name}']")

                if joint is None:
                    raise ValueError(f"Joint {joint_name} not found in URDF")

                limit = joint.find("limit")

                if limit is None:
                    raise ValueError(f"No limits for {joint_name}")

                lower = float(limit.get("lower"))
                upper = float(limit.get("upper"))

                limits.append([lower, upper])

            self.limits[side] = np.array(limits, dtype=float)

    def angles_dict(self, side, q):
        if side not in self.limits:
            raise ValueError("side must be left or right")

        q = np.asarray(q, dtype=float)

        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("q must contain 7 finite angles")

        return {
            f"{side}_{name}": float(angle)
            for name, angle in zip(self.JOINTS, q)
        }

    def position(self, side, q):
        angles = self.angles_dict(side, q)

        T = self.fk.calculate(side, angles)

        return T[:3, 3].copy()
        
    def kinematics(self, side, q):
        angles = self.angles_dict(side, q)
        T, Jv, Jw, names = self.fk.calculate_with_jacobian(side, angles)
        order = [names.index(f"{side}_{name}") for name in self.JOINTS]
        return T[:3, 3].copy(), T[:3, :3].copy(), Jv[:, order], Jw[:, order]

    def jacobian(self, side, q, eps=1e-5):
        return self.kinematics(side, q)[2]
        
    def solve(self,side,target,q_initial,max_iter=200,tol=0.003,damping=0.05):
        # use damped
        target = np.asarray(target, dtype=float).reshape(3)

        q = np.asarray(q_initial, dtype=float).copy()

        if max_iter < 1 or tol <= 0 or damping <= 0:
            raise ValueError("Invalid IK parameters")

        limits = self.limits[side]

        q = np.clip(q, limits[:, 0], limits[:, 1])

        for iteration in range(max_iter):

            p = self.position(side, q)
            error = target - p
            error_norm = np.linalg.norm(error)

            if error_norm < tol:
                return (q.copy(),True,float(error_norm),iteration)

            J = self.jacobian(side, q)
            A = (J @ J.T+ damping**2 * np.eye(3))
            dq = J.T @ np.linalg.solve(A, error)
            dq = np.clip(dq, -0.10, 0.10)
            q = q + 0.8 * dq
            q = np.clip(q, limits[:, 0], limits[:, 1])

        final_error = np.linalg.norm(target - self.position(side, q))

        return (q.copy(),False,float(final_error),max_iter)

    # fml: dont think we need this any more..(it is just for first step) but we dont use it anymore so i ll not delete it
    def solve_candidates(self,side,target,q_current,num_attempts=40,max_solutions=10,min_joint_distance=0.25,seed=42):
        #find multiple sol with different seeds
        if side not in self.limits:
            raise ValueError("side must be left or right")

        target = np.asarray(target, dtype=float).reshape(3)
        q_current = np.asarray(q_current, dtype=float)

        rng = np.random.default_rng(seed)

        limits = self.limits[side]
        lower = limits[:, 0]
        upper = limits[:, 1]

        candidates = []

        q_current = np.clip(q_current, lower, upper)

        for i in range(num_attempts):

            if i == 0:
                q_seed = q_current.copy()
            elif i < num_attempts // 2:
                q_seed = q_current + rng.normal(loc=0.0,scale=0.6,size=7)
            else:
                q_seed = rng.uniform(lower,upper)

            q_seed = np.clip(q_seed, lower, upper)

            q_sol, success, error, iterations = (self.solve(side,target,q_seed))

            if not success:
                continue
                
            is_new = all(np.linalg.norm(q_sol - c["q"]) > min_joint_distance for c in candidates)

            if not is_new:
                continue

            joint_distance = np.linalg.norm(q_sol - q_current)

            margin_lower = q_sol - lower
            margin_upper = upper - q_sol

            joint_limit_margin = float(np.min(np.minimum(margin_lower, margin_upper)))

            candidates.append({
                "q": q_sol.copy(),
                "position": self.position(side, q_sol),
                "error": float(error),
                "joint_distance": float(joint_distance),
                "joint_limit_margin": joint_limit_margin,
                "iterations": iterations
            })

            if len(candidates) >= max_solutions:
                break

        return candidates
