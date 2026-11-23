
import numpy as np

from .ik import BaxterIK

class BaxterDualIK:

    def __init__(self, urdf_path):
        self.ik = BaxterIK(urdf_path)

    def positions(self, q):
        q = np.asarray(q, dtype=float).reshape(14)
        return (self.ik.position("left", q[:7]),self.ik.position("right", q[7:]))

    def jacobian(self, q):
        q = np.asarray(q, dtype=float).reshape(14)
        J = np.zeros((6, 14), dtype=float)
        J[:3, :7] = self.ik.jacobian("left", q[:7])
        J[3:, 7:] = self.ik.jacobian("right", q[7:])
        return J

    @staticmethod
    def contact_targets(center, radius, angle_deg=0.0):
        center = np.asarray(center, dtype=float).reshape(3)
        radius = float(radius)

        if (not np.all(np.isfinite(center))or not np.isfinite(radius)or radius <= 0):
            raise ValueError("Sphere center must be finite and radius positive")
        theta = np.deg2rad(angle_deg)
        normal = np.array([np.sin(theta),np.cos(theta),0.0])
        target_left = center + radius * normal
        target_right = center - radius * normal
        return target_left, target_right

    def solve(self, target_left, target_right,q_left_initial, q_right_initial,max_iter=250, tol=0.004, damping=0.05):
        targets = np.concatenate((
            np.asarray(target_left, dtype=float).reshape(3),
            np.asarray(target_right, dtype=float).reshape(3)))

        q = np.concatenate((
            np.asarray(q_left_initial, dtype=float).reshape(7),
            np.asarray(q_right_initial, dtype=float).reshape(7))).copy()

        if max_iter < 1 or tol <= 0 or damping <= 0:
            raise ValueError("Invalid IK parameters")

        if (not np.all(np.isfinite(targets))or not np.all(np.isfinite(q))):
            raise ValueError("Targets and joint angles must be finite")

        limits = np.vstack((self.ik.limits["left"],self.ik.limits["right"]))
        q = np.clip(q, limits[:, 0], limits[:, 1])
        for iteration in range(max_iter):
            p_left, p_right = self.positions(q)
            current_positions = np.concatenate((p_left,p_right))
            error = targets - current_positions
            left_error = np.linalg.norm(error[:3])
            right_error = np.linalg.norm(error[3:])
            largest_error = max(left_error, right_error)

            if largest_error < tol:
                return (q.copy(),True,float(largest_error),iteration)
            J = self.jacobian(q)
            A = J @ J.T + damping**2 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, error)
            dq = np.clip(dq, -0.10, 0.10)
            q = np.clip(q + 0.8 * dq,limits[:, 0],limits[:, 1])

        p_left, p_right = self.positions(q)
        largest_error = max(np.linalg.norm(targets[:3] - p_left),np.linalg.norm(targets[3:] - p_right))

        return (q.copy(),False,float(largest_error),max_iter)

    def solve_candidates(self,center,radius,q_left_current,q_right_current,contact_angles=(-40, -20, 0, 20, 40)):
        q_current = np.concatenate((
            np.asarray(q_left_current, dtype=float).reshape(7),
            np.asarray(q_right_current, dtype=float).reshape(7)))

        candidates = []

        for angle in contact_angles:
            target_left, target_right = self.contact_targets(center,radius,angle)
            q, success, error, iterations = self.solve(target_left,target_right,q_current[:7],q_current[7:])

            if not success:
                continue

            actual_left, actual_right = self.positions(q)

            candidates.append({
                "q": q,
                "q_left": q[:7].copy(),
                "q_right": q[7:].copy(),
                "target_left": target_left,
                "target_right": target_right,
                "position_left": actual_left,
                "position_right": actual_right,
                "angle_deg": float(angle),
                "error": float(error),
                "iterations": iterations
            })

        return candidates
