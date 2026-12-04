
import numpy as np

from .ik import BaxterIK

# constants
WEIGHTS = (2.0, 5.0, 1.0, 1.0, 1.0, 0.5) #center, left, right, shoulder, wrist, bubble drop
DAMPING = 0.05
TOL = 0.004
SECONDARY_TOL = 1e-6
SECONDARY_ALPHA = 0.02
MAX_ITER_PRIMARY = 250
MAX_ITER_SECONDARY = 800
STEP_CLAMP = 0.10
RELAXATION = 0.8

# intended orientation
SHOULDER = np.array([0.0, -0.5]) #"natural" shoulders
WRIST = np.array([0.0, 0.0, 0.0]) #"straight wrist"

class BaxterDualIK:

    def __init__(self, urdf_path):
        self.ik = BaxterIK(urdf_path)
        self.limits = np.vstack((self.ik.limits["left"], self.ik.limits["right"]))
        self.pop_height = None

    def positions(self, q):
        q = np.asarray(q, dtype=float).reshape(14)
        return (self.ik.position("left", q[:7]), self.ik.position("right", q[7:]))

    def jacobian(self, q):
        q = np.asarray(q, dtype=float).reshape(14)
        J = np.zeros((6, 14), dtype=float)
        J[:3, :7] = self.ik.jacobian("left", q[:7])
        J[3:, 7:] = self.ik.jacobian("right", q[7:])
        return J

    @staticmethod
    def contact_normal(theta, phi):
        return np.array([np.cos(phi) * np.sin(theta), np.cos(phi) * np.cos(theta), np.sin(phi)])

    @staticmethod
    def contact_targets(center, radius, left_angle_deg=0.0, right_angle_deg=None, left_elevation_deg=0.0, right_elevation_deg=0.0):
        center = np.asarray(center, dtype=float).reshape(3)
        radius = float(radius)

        if not np.all(np.isfinite(center)) or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Sphere center must be finite and radius positive")
        if right_angle_deg is None:
            right_angle_deg = left_angle_deg
	    #theta and phi	 
        tl, tr, pl, pr = np.deg2rad([left_angle_deg,right_angle_deg,left_elevation_deg,right_elevation_deg])
        nl = BaxterDualIK.contact_normal(tl, pl)
        nr = BaxterDualIK.contact_normal(tr, pr)
        target_left = center + radius * nl
        target_right = center - radius * nr
        return target_left, target_right

    @staticmethod
    def normal_derivatives(theta, phi):
        dn_theta = np.array([np.cos(phi) * np.cos(theta),-np.cos(phi) * np.sin(theta),0.0])
        dn_phi = np.array([-np.sin(phi) * np.sin(theta),-np.sin(phi) * np.cos(theta),np.cos(phi)])
        return dn_theta, dn_phi

    @staticmethod
    def bubble_center(center_spawn, h):
        c = np.asarray(center_spawn, dtype=float).reshape(3).copy()
        c[2] = h
        return c

    def augmented_jacobian(self, z, radius):
        # z = [q, tl, tr, pl, pr, hb]
        J = np.zeros((6, 19))
        J[:, :14] = self.jacobian(z[:14])
        tl, tr, pl, pr = z[14:18]
        dl_t, dl_p = self.normal_derivatives(tl, pl)
        dr_t, dr_p = self.normal_derivatives(tr, pr)
        J[:3, 14] = -radius * dl_t
        J[:3, 16] = -radius * dl_p
        J[3:, 15] = radius * dr_t
        J[3:, 17] = radius * dr_p
        J[:3, 18] = np.array([0.0, 0.0, -1.0])
        J[3:, 18] = np.array([0.0, 0.0, -1.0])
        return J

    def secondary_cost(self, z, q_current):
        wc, wl, wr, ws, ww, wb = WEIGHTS
        tl, tr, pl, pr, hb = z[14:19]
        nl = self.contact_normal(tl, pl)
        nr = self.contact_normal(tr, pr)

        #1: contact pos to bubble center
        h_center = 0.5 * np.dot(nl - nr, nl - nr)
        
        #2: injured left arm
        dl = z[:7] - q_current[:7]
        h_left = 0.5 * np.dot(dl, dl)
        
        #3: healthy right arm
        dr = z[7:14] - q_current[7:]
        h_right = 0.5 * np.dot(dr, dr)

        #4: shoulder and wrist limits
        h_shoulder = 0.0
        h_wrist = 0.0
        for arm_start in (0, 7):
            ds = z[arm_start: arm_start+2] - SHOULDER
            h_shoulder += 0.5 * np.dot(ds, ds)

            dw = z[arm_start+4: arm_start+7] - WRIST
            h_wrist += 0.5 * np.dot(dw, dw)

        #5: bubble drop limit
        h_bubble = 0.0 if self.pop_height is None else 0.5 * np.dot(self.pop_height - hb, self.pop_height - hb)
        
        return float(wc * h_center + wl * h_left + wr * h_right + ws * h_shoulder + ww * h_wrist + wb * h_bubble)

    def secondary_gradient(self, z, q_current):
        wc, wl, wr, ws, ww, wb = WEIGHTS
        tl, tr, pl, pr, hb = z[14:19]
        nl = self.contact_normal(tl, pl)
        nr = self.contact_normal(tr, pr)
        grad = np.zeros(19)
        grad[:7] = wl * (z[:7] - q_current[:7])
        grad[7:14] = wr * (z[7:14] - q_current[7:14])
        dl_t, dl_p = self.normal_derivatives(tl, pl)
        dr_t, dr_p = self.normal_derivatives(tr, pr)
        grad[14] = -wc * np.dot(dl_t, nr)
        grad[15] = -wc * np.dot(nl, dr_t)
        grad[16] = -wc * np.dot(dl_p, nr)
        grad[17] = -wc * np.dot(nl, dr_p)

        if self.pop_height is not None:
            grad[18] = -wb * (self.pop_height - hb)

        for arm_start in (0, 7):
            grad[arm_start:arm_start+2] += ws * (z[arm_start:arm_start+2] - SHOULDER)
            grad[arm_start+4:arm_start+7] += ww * (z[arm_start+4:arm_start+7] - WRIST)

        return grad

    def solve_primary(self, target_left, target_right, q_left_initial, q_right_initial, max_iter=MAX_ITER_PRIMARY, tol=TOL):
        targets = np.concatenate((
            np.asarray(target_left, dtype=float).reshape(3),
            np.asarray(target_right, dtype=float).reshape(3)))

        q = np.concatenate((
            np.asarray(q_left_initial, dtype=float).reshape(7),
            np.asarray(q_right_initial, dtype=float).reshape(7))).copy()

        if max_iter < 1 or tol <= 0 or DAMPING <= 0:
            raise ValueError("Invalid IK parameters")

        if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(q)):
            raise ValueError("Targets and joint angles must be finite")
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        for iteration in range(max_iter):
            p_left, p_right = self.positions(q)
            current_positions = np.concatenate((p_left, p_right))
            error = targets - current_positions
            left_error = np.linalg.norm(error[:3])
            right_error = np.linalg.norm(error[3:])
            largest_error = max(left_error, right_error)

            if largest_error < tol:
                return (q.copy(), True, float(largest_error), iteration)
            J = self.jacobian(q)
            A = J @ J.T + DAMPING**2 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, error)
            dq = np.clip(dq, -STEP_CLAMP, STEP_CLAMP)
            q = np.clip(q + RELAXATION * dq, self.limits[:, 0], self.limits[:, 1])

        p_left, p_right = self.positions(q)
        largest_error = max(np.linalg.norm(targets[:3] - p_left),np.linalg.norm(targets[3:] - p_right))

        return (q.copy(), bool(largest_error < tol), float(largest_error), max_iter)

    def solve_secondary(self, z, q_current, center, radius, h_lower, h_upper, max_steps=MAX_ITER_SECONDARY):
        tl, tr, pl, pr = np.rad2deg(z[14:18])
        for step in range(max_steps):
            grad = self.secondary_gradient(z, q_current)
            J_aug = self.augmented_jacobian(z, radius)
            J_inv = J_aug.T @ np.linalg.inv(
                J_aug @ J_aug.T + DAMPING**2 * np.eye(6))
            N = np.eye(19) - J_inv @ J_aug

            step_dir = N @ (-grad)
            if np.linalg.norm(step_dir) < SECONDARY_TOL:
                return z, "converged"
            z = z + SECONDARY_ALPHA * step_dir
            z[:14] = np.clip(z[:14], self.limits[:, 0], self.limits[:, 1])
            z[18] = np.clip(z[18], h_lower, h_upper)

            # Include if problems with primary drifting
            tl, tr, pl, pr = np.rad2deg(z[14:18])
            c = self.bubble_center(center, z[18])
            target_left, target_right = self.contact_targets(c, radius, tl, tr, pl, pr)
            q_fixed, success, error, _ = self.solve_primary(target_left, target_right, z[:7], z[7:14], max_iter=10, tol=TOL)
            if success:
                z[:14] = q_fixed

        return z, "max_steps"

    def solve(self, center, radius, q_left_current, q_right_current, h_lower=None, h_upper=None):
        center = np.asarray(center, dtype=float).reshape(3)
        q_current = np.concatenate((q_left_current, q_right_current))

        h_upper = center[2] if h_upper is None else min(h_upper, center[2])
        h_lower = h_upper if h_lower is None else min(h_lower, h_upper)
        self.pop_height = h_upper
        h0 = h_upper
        c0 = self.bubble_center(center, h0)
        
        initial_angles = [0, 90, 180, 270] #starting approaches
        best = None
        
        for angle in initial_angles:
            target_left, target_right = self.contact_targets(c0, radius, angle, angle)
            q, success, error, iterations = self.solve_primary(target_left, target_right, q_current[:7], q_current[7:14],tol=TOL)
            if not success:
                continue

            z = np.concatenate((q, np.deg2rad([angle, angle, 0, 0]), [h0]))
            cost_before = self.secondary_cost(z, q_current)
            z, status = self.solve_secondary(z, q_current, center, radius, h_lower, h_upper)

            error, tgt_l, tgt_r, act_l, act_r = self.verify(z, center, radius)
            if error >= TOL:
                continue

            cost = self.secondary_cost(z, q_current)
            if best is None or cost<best["cost"]:
                tl, tr, pl, pr = np.rad2deg(z[14:18])
                hb = float(z[18])
                best = {
                    "q": z[:14].copy(),
                    "q_left": z[:7].copy(),
                    "q_right": z[7:14].copy(),
                    "z": z.copy(),
                    "target_left": tgt_l,
                    "target_right": tgt_r,
                    "position_left": act_l,
                    "position_right": act_r,
                    "angle_left_deg": float(tl),
                    "angle_right_deg": float(tr),
                    "elevation_left_deg": float(pl),
                    "elevation_right_deg": float(pr),
                    "bubble_height": hb,
                    "center_pop": self.bubble_center(center, hb),
                    "cost_before": float(cost_before),
                    "cost": float(cost),
                    "error": float(error),
                    "secondary_status": status,
                }
        return best

    def verify(self, z, center, radius):
        tl, tr, pl, pr = np.rad2deg(z[14:18])
        c = self.bubble_center(center, z[18])
        target_left, target_right = self.contact_targets(c, radius, tl, tr, pl, pr)
        actual_left, actual_right = self.positions(z[:14])
        error = max(np.linalg.norm(target_left - actual_left), np.linalg.norm(target_right - actual_right))
        return error, target_left, target_right, actual_left, actual_right