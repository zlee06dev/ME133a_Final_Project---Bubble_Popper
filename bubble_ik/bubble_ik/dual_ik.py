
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
    def contact_normal(theta, phi):
        return np.array([np.cos(phi) * np.sin(theta),np.cos(phi) * np.cos(theta),np.sin(phi)])

    @staticmethod
    def contact_targets(center, radius, left_angle_deg=0.0, right_angle_deg=None, left_elevation_deg=0.0,right_elevation_deg=0.0):
        center = np.asarray(center, dtype=float).reshape(3)
        radius = float(radius)

        if (not np.all(np.isfinite(center))or not np.isfinite(radius)or radius <= 0):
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
		#see notes on doc why i define it like this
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
        
    #fml: weights not sure here and can be edited
    def secondary_cost(self, z, q_current,weights=(2.0, 5.0, 1.0)):
        wc, wl, wr = weights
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
        
        #TODO: need to add limits for shoulder, elbow, and wrist here
        #TODO: also hand should face the center!!! all coeff also need edit to suitable ones

        return float(wc * h_center+ wl * h_left+ wr * h_right)
        
    def secondary_gradient(self, z, q_current,weights=(2.0, 5.0, 1.0)):
		wc, wl, wr = weights
		tl, tr, pl, pr = z[14:18]
		nl = self.contact_normal(tl, pl)
        nr = self.contact_normal(tr, pr)
		grad = np.zeros(18)
		grad[:7] = wl * (z[:7] - q_current[:7])
		grad[:14] = wl * (z[:14] - q_current[:14])
		dl_t,dl_p = self.normal_derivatives(tl,pl)
		dr_t,dr_p = self.normal_derivatives(tr,pr)
		grad[14] = -wc * np.dot(dl_t,nr)
		grad[15] = -wc * np.dot(nl,dr_t)
		grad[16] = -wc * np.dot(dl_p,nr)
		grad[17] = -wc * np.dot(nl,dr_p)
		return grad
		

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
