
import numpy as np

from .ik import BaxterIK

#constants
WEIGHTS = (2.0, 5.0, 1.0, 1.0, 1.0) #center, left, right, shoulder, wrist
DAMPING = 0.05
TOL = 0.004
SECONDARY_TOL = 1e-6
SECONDARY_ALPHA = 0.02
MAX_ITER_PRIMARY = 250
MAX_ITER_SECONDARY = 800
STEP_CLAMP = 0.10
RELAXATION = 0.8

#intended orientation
SHOULDER = np.array([0.0, -0.5]) #"natural" shoulders
WRIST = np.array([0.0, 0.0, 0.0]) #"straight wrist"

class BaxterDualIK:

    def __init__(self, urdf_path):
        self.ik = BaxterIK(urdf_path)
        self.limits = np.vstack((self.ik.limits["left"], self.ik.limits["right"]))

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

    def augmented_jacobian(self, z, radius):
        J = np.zeros((6, 18))
        J[:, :14] = self.jacobian(z[:14])
        tl, tr, pl, pr = z[14:18]
        dl_t, dl_p = self.normal_derivatives(tl, pl)
        dr_t, dr_p = self.normal_derivatives(tr, pr)
        J[:3, 14] = -radius * dl_t
        J[:3, 16] = -radius * dl_p
        J[3:, 15] = radius * dr_t
        J[3:, 17] = radius * dr_p
        return J

    def secondary_cost(self, z, q_current):
        wc, wl, wr, ws, ww = WEIGHTS
        tl, tr, pl, pr = z[14:18]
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

        #TODO: hand should face the center

        return float(wc * h_center + wl * h_left + wr * h_right + ws * h_shoulder + ww * h_wrist)

    def secondary_gradient(self, z, q_current):
        wc, wl, wr, ws, ww = WEIGHTS
        tl, tr, pl, pr = z[14:18]
        nl = self.contact_normal(tl, pl)
        nr = self.contact_normal(tr, pr)
        grad = np.zeros(18)
        grad[:7] = wl * (z[:7] - q_current[:7])
        grad[7:14] = wr * (z[7:14] - q_current[7:14])
        dl_t, dl_p = self.normal_derivatives(tl, pl)
        dr_t, dr_p = self.normal_derivatives(tr, pr)
        grad[14] = -wc * np.dot(dl_t, nr)
        grad[15] = -wc * np.dot(nl, dr_t)
        grad[16] = -wc * np.dot(dl_p, nr)
        grad[17] = -wc * np.dot(nl, dr_p)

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

    def solve_secondary(self, z, q_current, center, radius, max_steps=MAX_ITER_SECONDARY):
        tl, tr, pl, pr = np.rad2deg(z[14:18])

        for step in range(max_steps):
            grad = self.secondary_gradient(z, q_current)
            J_aug = self.augmented_jacobian(z, radius)
            J_inv = J_aug.T @ np.linalg.inv(
                J_aug @ J_aug.T + DAMPING**2 * np.eye(6))
            N = np.eye(18) - J_inv @ J_aug

            step_dir = N @ (-grad)
            if np.linalg.norm(step_dir) < SECONDARY_TOL:
                return z, "converged"
            z = z + SECONDARY_ALPHA * step_dir
            z[:14] = np.clip(z[:14], self.limits[:, 0], self.limits[:, 1])

            # Include if problems with primary drifting
            tl, tr, pl, pr = np.rad2deg(z[14:18])
            target_left, target_right = self.contact_targets(center, radius, tl, tr, pl, pr)
            q_fixed, success, error, _ = self.solve_primary(target_left, target_right, z[:7], z[7:14], max_iter=10, tol=TOL)
            if success:
                z[:14] = q_fixed

        return z, "max_steps"

    def solve(self, center, radius, q_left_current, q_right_current):
        # fml: just a rough idea here, may need to edit
        q_current = np.concatenate((q_left_current, q_right_current))
        angles_initial = np.zeros(4)
        target_left, target_right = self.contact_targets(center, radius,*np.rad2deg(angles_initial))
        q, success, error, iterations = self.solve_primary(target_left,target_right,q_current[:7],q_current[7:14],tol=TOL)
        if not success:
            return None
        z = np.concatenate((q, angles_initial))
        cost_before = self.secondary_cost(z, q_current)
        z, status = self.solve_secondary(z, q_current, center, radius)
        q = z[:14].copy()
        tl, tr, pl, pr = np.rad2deg(z[14:18])
        target_left, target_right = self.contact_targets(center, radius, tl, tr, pl, pr)
        actual_left, actual_right = self.positions(q)
        error = max(np.linalg.norm(target_left - actual_left),np.linalg.norm(target_right - actual_right))
        if error >= TOL:
            return None
        return {
            "q": q,
            "q_left": q[:7].copy(),
            "q_right": q[7:14].copy(),
            "target_left": target_left,
            "target_right": target_right,
            "position_left": actual_left,
            "position_right": actual_right,
            "angle_left_deg": float(tl),
            "angle_right_deg": float(tr),
            "elevation_left_deg": float(pl),
            "elevation_right_deg": float(pr),
            "cost_before": float(cost_before),
            "cost": self.secondary_cost(z, q_current),
            "error": float(error),
            "secondary_status": status,
        }

    def solve_candidates(self, center, radius, q_left, q_right, num_angles=12, num_elevations=3, max_solutions=10,min_joint_distance=0.25):
        candidates = []
        angles = np.linspace(0, 360, num_angles, endpoint=False) #0-330 in 30deg increments
        elevations = np.linspace(-15, 15, num_elevations) #[-15, 0, 15]
        
        for angle_deg in angles:
            for elev_deg in elevations:
                target_left, target_right = self.contact_targets(center, radius, angle_deg, angle_deg, elev_deg, elev_deg)
                q, success, error, iterations = self.solve_primary(target_left,target_right,q_left, q_right)
                if not success:
                    continue
                is_new = all(np.linalg.norm(q - c["q"]) > min_joint_distance for c in candidates)
                if not is_new:
                    continue

                candidates.append({
                    "q_left": q[:7],
                    "q_right": q[7:14],
                    "q": q,
                    "angle_deg": angle_deg,
                    "elevation_deg": elev_deg,
                    "angles": np.deg2rad([angle_deg, angle_deg, elev_deg, elev_deg]),
                    "error": error
                })
                
                if len(candidates) >= max_solutions:
                    return candidates

        return candidates

    def verify(self, z, center, radius):
        # Max contact error of an 18-vector z (q + contact angles)
        tl, tr, pl, pr = np.rad2deg(z[14:18])
        target_left, target_right = self.contact_targets(center, radius, tl, tr, pl, pr)
        actual_left, actual_right = self.positions(z[:14])
        error = max(np.linalg.norm(target_left - actual_left), np.linalg.norm(target_right - actual_right))
        return error, target_left, target_right, actual_left, actual_right

    def best_candidate(self, center, radius, q_left_current, q_right_current, candidates=None, refine_top=3):
        """Select best candidate from secondary_cost score, run secondary to improve posture, verify
        
        1. Sweep contact angles for seeds (solve_candidates), unless given.
        2. Rank seeds by secondary cost.
        3. Refine the top 'refine_top' with the null-space secondary task.
        4. Keep the lowest-cost result that stil touches the bubble.
        Return a dict like solve(), or None if nothing valid.
        """
        center = np.asarray(center, dtype=float).reshape(3)
        q_current = np.concatenate((np.asarray(q_left_current, dtype=float).reshape(7), np.asarray(q_right_current, dtype=float).reshape(7)))

        if candidates is None:
            candidates = self.solve_candidates(center, radius, q_current[:7], q_current[7:])

        if not candidates:
            return None

        # Rank the raw seeds by cost
        seeds = []
        for c in candidates:
            z = np.concatenate((c["q"], c["angles"]))
            seeds.append((self.secondary_cost(z, q_current), z))

        seeds.sort(key=lambda s: s[0])

        best = None
        for cost_before, z0 in seeds[:refine_top]:
            z, status = self.solve_secondary(z0.copy(), q_current, center, radius)
            error, tgt_l, tgt_r, act_l, act_r = self.verify(z, center, radius)

            if error >= TOL:
                # Secondary drifted off the bubble --> fall back to the raw seed
                z, status = z0, "seef_only"
                error, tgt_l, tgt_r, act_l, act_r = self.verify(z, center, radius)

                if error >= TOL:
                    continue

            cost = self.secondary_cost(z, q_current)
            if best is None or cost < best["cost"]:
                tl, tr, pl, pr = np.rad2deg(z[14:18])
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
                    "cost_before": float(cost_before),
                    "cost": float(cost),
                    "error": float(error),
                    "secondary_status": status,
                }
                
        return best