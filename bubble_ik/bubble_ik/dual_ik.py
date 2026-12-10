
import numpy as np

from .ik import BaxterIK

PREFERRED = np.array([
    [-1.4,  1.4],    # s0
    [-2.1,  0.0],    # s1
    [-1.0,  1.1],    # e0
    [ 0.3,  2.2],    # e1
    [-0.3,  0.3],    # w0
    [ 0.0,  1.1],    # w1
    [-0.5,  0.5]     # w2
])
POSTURE_SCALE = np.array([0.3, 0.3, 0.5, 0.3, 0.5, 0.2, 0.5])
WEIGHTS = np.array([7.0, 4.0, 2.0, 1.0, 0.2, 6.0])
MIDPOINT_ZONE = 0.1
MIDPOINT_SCALE = 0.1
DAMPING = 0.05
MAX_ITER_PRIMARY = 100
MAX_ITER_SECONDARY = 150
SECONDARY_GAIN = 0.1
PROJECTED_TOL = 0.0004
COST_TOL = 0.0000001
STEP_CLAMP = 0.10
SPHERE_TOL = 0.00001
HEIGHT_SCALE = 0.2

class BaxterDualIK:

    def __init__(self, urdf_path):
        self.ik = BaxterIK(urdf_path)
        self.limits = np.vstack((self.ik.limits["left"], self.ik.limits["right"]))
        self.geom = None
       
    @staticmethod
    def bubble_center(center_spawn, h):
        c = np.asarray(center_spawn, dtype=float).reshape(3).copy()
        c[2] = h
        return c

    def geometry(self, z, center):
        key = np.r_[z, center]
        cache = self.geom
        if cache is not None and np.array_equal(key, cache[0]):
            return cache[1]
        pL, _, JL, _ = self.ik.kinematics('left', z[:7])
        pR, _, JR, _ = self.ik.kinematics('right', z[7:14])
        c = self.bubble_center(center, z[14])
        A = np.zeros((3, 15))
        B = np.zeros((3, 15))
        A[:, :7] = JL
        B[:, 7:14] = JR
        A[2, 14] = -1 
        B[2, 14] = -1
        data = (pL-c, pR-c, A, B, c)
        self.geom = (key, data)
        return data
     
    #define primary task to be the distance from hand to bubble center be r
    def primary_error(self, z, center, radius):
        a, b, _, _, _ = self.geometry(z, center)
        return (np.array([np.linalg.norm(a), np.linalg.norm(b)]) - radius) / radius
        
    def augmented_jacobian(self, z, center, radius):
        a, b, A, B, _ = self.geometry(z, center)
        na = max(np.linalg.norm(a), 1e-12)
        nb = max(np.linalg.norm(b), 1e-12)
        J = np.vstack((a @ A / na,b @ B / nb))
        return J / radius
    
    #fml: I edit previous way, the method I use here is comfortable-range quadratic cost 
    @staticmethod
    def range_penalty(x, lo, hi, scale):
        d = x - np.clip(x, lo, hi)
        cost = 0.5 * np.mean((d / scale)**2)
        gradient = d / (scale**2 * len(x))
        return cost, gradient
        
    def secondary_terms(self, z, q_current, center, radius, h_lower, h_upper):
        a, b, A, B, _ = self.geometry(z, center)
        costs, G = np.zeros(6), np.zeros((6, 15))
        
        #1: posture (shoulder, elbow, wrist)
        costs[0], G[0, :14] = self.range_penalty(z[:14], np.tile(PREFERRED[:, 0], 2),np.tile(PREFERRED[:, 1], 2), np.tile(POSTURE_SCALE, 2))
        
        #2: contact midpoint to bubble center
        m = (a + b) / (2 * radius)
        d = np.linalg.norm(m)
        excess = max(0., d - MIDPOINT_ZONE)
        costs[1] = 0.5 * (excess / MIDPOINT_SCALE)**2
        if excess > 0:
            G[1] = (excess / MIDPOINT_SCALE**2) * (m / d) @ ((A+B)/(2*radius))
         
        #3: injured left arm
        costs[2], G[2, :7] = self.range_penalty(z[:7] - q_current[:7],-0.55,0.55,0.3)
        
        #4: healthy right arm
        costs[3], G[3, 7:14] = self.range_penalty(z[7:14] - q_current[7:14],-0.7,0.7,0.6)
        
        #5: bubble height
        span = h_upper - h_lower
        if span > 0:
            excess = max(0., h_upper - .25*span - z[14])
            scale = max(span, .05)
            costs[4] = .5*(excess/scale)**2
            G[4, 14] = -excess/scale**2
        
        #6: anti-crossing
        dside = np.array([a[1], -b[1]]) / radius
        Dside = np.vstack((A[1], -B[1])) / radius
        excess_side = np.maximum(0., 0.15 - dside)
        costs[5] = 0.5 * np.sum((excess_side / 0.3)**2)
        G[5] = -(excess_side / 0.3**2) @ Dside
        return costs, G

    def secondary_cost(self, z, q_current, center, radius, h_lower, h_upper):
        costs, _ = self.secondary_terms(z, q_current, center, radius, h_lower, h_upper)
        return float(WEIGHTS @ costs)

    def secondary_gradient(self, z, q_current, center, radius, h_lower, h_upper):
        _, G = self.secondary_terms(z, q_current, center, radius, h_lower, h_upper)
        return WEIGHTS @ G
        
    def solve_primary(self, z, center, radius, h_lower, h_upper, max_iter=MAX_ITER_PRIMARY, tol=SPHERE_TOL):
        z = np.asarray(z, dtype=float).reshape(15).copy()
        lower = np.r_[self.limits[:, 0], h_lower]
        upper = np.r_[self.limits[:, 1], h_upper]
        z = np.clip(z, lower, upper)
        S = np.r_[np.ones(14), HEIGHT_SCALE]
        
        for iteration in range(max_iter):
            F = self.primary_error(z, center, radius)
            error = float(np.max(np.abs(F)) * radius)
            if error <= tol:
                return z, True, error, iteration
                
            # use damp here, also add scaled factor
            J = self.augmented_jacobian(z, center, radius) * S
            du = -J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(2), F)
            du *= min(1., STEP_CLAMP / max(np.max(np.abs(du)), 1e-12))
            dz = S * du
            
            #line search: dont know how far should move so try different ones and find the best
            for alpha in (1., .5, .25, .125, .0625, .015625):
                trial = np.clip(z + alpha * dz, lower, upper)
                Ft = self.primary_error(trial, center, radius)
                if np.linalg.norm(Ft) < np.linalg.norm(F):
                    z = trial
                    break
            else:
                return z, False, error, iteration + 1

        error = float(np.max(np.abs(self.primary_error(z, center, radius))) * radius)
        return z, error <= tol, error, max_iter


    def solve_secondary(self, z, q_current, center, radius, h_lower, h_upper, max_steps=MAX_ITER_SECONDARY):
        z = np.asarray(z, dtype=float).reshape(15).copy()
        lower = np.r_[self.limits[:, 0], h_lower]
        upper = np.r_[self.limits[:, 1], h_upper]
        S = np.r_[np.ones(14), HEIGHT_SCALE]
        args = (q_current, center, radius, h_lower, h_upper)
        cost = self.secondary_cost(z,*args)
        small = 0

        for step in range(max_steps):
            F = self.primary_error(z, center, radius)
            J = self.augmented_jacobian(z, center, radius) * S
            grad = S * self.secondary_gradient(z, *args)

            du_primary = -J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(2), F)
            #secondary task
            N = np.eye(15) - np.linalg.pinv(J) @ J
            direction = -N @ grad
            if np.linalg.norm(direction) < PROJECTED_TOL:
                return z, "projected_stationary"

            du = du_primary + SECONDARY_GAIN * direction
            du *= min(1., STEP_CLAMP / max(np.max(np.abs(du)), 1e-12))
            dz = S * du
            #line search: dont know how far should move so try different ones and find the best
            for alpha in (1., .5, .25, .125, .0625, .015625, .00390625):
                trial = np.clip(z + alpha * dz, lower, upper)
                trial, success, _, _ = self.solve_primary(trial, center, radius, h_lower, h_upper, max_iter=12)
                if not success:
                    continue
                new_cost = self.secondary_cost(trial, *args)
                if new_cost < cost - 1e-10:
                    small = small + 1 if cost - new_cost < COST_TOL else 0
                    z, cost = trial, new_cost
                    break
            else:
                return z, "stalled"

            if small >= 5:
                return z, "small_cost_improvement"

        return z, "max_steps"


    def solve(self, center, radius, q_left_current, q_right_current, h_lower=None, h_upper=None):
        center = np.asarray(center, dtype=float).reshape(3)
        radius = float(radius)
        q_current = np.r_[q_left_current, q_right_current].astype(float).reshape(14)
        if radius <= 0 or not np.all(np.isfinite(np.r_[center, radius, q_current])):
            raise ValueError("Invalid sphere or joint configuration")

        h_upper = center[2] if h_upper is None else min(h_upper, center[2])
        h_lower = h_upper if h_lower is None else h_lower
        if not np.all(np.isfinite([h_lower, h_upper])) or h_lower > h_upper:
            return None
        z0 = np.r_[q_current, h_upper]
        z, success, error, iterations = self.solve_primary(
            z0, center, radius, h_lower, h_upper)
        if not success:
            return None

        args = (q_current, center, radius, h_lower, h_upper)
        cost_before = self.secondary_cost(z, *args)
        z, status = self.solve_secondary(z, *args)
        error, tgt_l, tgt_r, act_l, act_r = self.verify(z, center, radius)
        if not np.isfinite(error) or error > SPHERE_TOL:
            return None
        costs, _ = self.secondary_terms(z, *args)
        c = self.bubble_center(center, z[14])
        return {
            "q": z[:14].copy(), "q_left": z[:7].copy(), "q_right": z[7:14].copy(),
            "z": z.copy(), 
            "target_left": tgt_l, 
            "target_right": tgt_r,
            "position_left": act_l, "position_right": act_r,
            "bubble_height": float(z[14]), 
            "center_pop": c,
            "cost_before": float(cost_before), 
            "cost": float(WEIGHTS @ costs),
            "cost_components": costs, 
            "error": float(error), 
            "secondary_status": status,
            "midpoint_ratio": float(np.linalg.norm((act_l + act_r)/2 - c) / radius),
            "crossed": bool(act_l[1] <= act_r[1]),
        }

    def verify(self, z, center, radius):
        a, b, _, _, c = self.geometry(z, center)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        error = max(abs(na - radius), abs(nb - radius))
        actual_left, actual_right = c + a, c + b
        if min(na, nb) <= 1e-12:
            return float(error), None, None, actual_left, actual_right
        target_left = c + radius * a / na
        target_right = c + radius * b / nb
        return float(error), target_left, target_right, actual_left, actual_right

