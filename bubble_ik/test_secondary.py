import os
import numpy as np

from ament_index_python.packages import get_package_share_directory
from bubble_ik.dual_ik import BaxterDualIK

urdf_path = os.path.join(
    get_package_share_directory("baxter_description"),
    "urdf", "baxter.urdf")

dual = BaxterDualIK(urdf_path)

q_left = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0])
q_right = q_left.copy()
center = np.array([0.6, 0.0, 0.3])
radius = 0.15

#primary
target_left, target_right = dual.contact_targets(center, radius)
q, success, error, iters = dual.solve_primary(target_left, target_right, q_left, q_right)
print("Primary success:", success)
print("Error:", error)

#build z, check secondary cost before optimization
q_current = np.concatenate((q_left, q_right))
z = np.concatenate((q, np.zeros(4)))
cost_before = dual.secondary_cost(z, q_current)
print("Cost before secondary:", cost_before)
print("Shoulders L:", np.round(z[0:2], 3), "R:", np.round(z[7:9], 3))
print("Wrists    L:", np.round(z[4:7], 3), "R:", np.round(z[11:14], 3))

#secondary
z_opt, status = dual.solve_secondary(z.copy(), q_current, center, radius)
cost_after = dual.secondary_cost(z_opt, q_current)
print("\nSecondary status:", status)
print("Cost after secondary:", cost_after)
print("Shoulders L:", np.round(z_opt[0:2], 3), "R:", np.round(z_opt[7:9], 3))
print("Wrists    L:", np.round(z_opt[4:7], 3), "R:", np.round(z_opt[11:14], 3))

#drift from bubble
tl, tr, pl, pr = np.rad2deg(z_opt[14:18])
t_left, t_right = dual.contact_targets(center, radius, tl, tr, pl, pr)
a_left, a_right = dual.positions(z_opt[:14])
drift = max(np.linalg.norm(t_left - a_left), np.linalg.norm(t_right - a_right))
print("\nContact drift:", drift)

#best candidate
best = dual.best_candidate(center, radius, q_left, q_right)
print("\nCost before:", best["cost_before"])
print("Current cost:", best["cost"])
print("Error:", best["error"])

# print(f"{'alpha':>6} {'steps':>6} {'cost':>8} {'drift_mm':>9} {'status':>10} {'sec':>6}")
# for alpha in (0.005, 0.01, 0.02, 0.05, 0.1):
#     D.SECONDARY_ALPHA = alpha                      # read at runtime -> works
#     for steps in (100, 300, 500, 800):
#         t0 = time.time()
#         z, status = dual.solve_secondary(z0.copy(), q_cur, center, radius,
#                                          max_steps=steps)   # must pass explicitly
#         dt = time.time() - t0
#         drift = dual.verify(z, center, radius)[0]
#         print(f"{alpha:6.2f} {steps:6d} {dual.secondary_cost(z, q_cur):8.3f} "
#               f"{drift*1000:9.2f} {status:>10} {dt:6.1f}")