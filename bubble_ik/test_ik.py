
import os
import numpy as np

from ament_index_python.packages import get_package_share_directory
from bubble_ik.ik import BaxterIK


urdf_path = os.path.join(
    get_package_share_directory("baxter_description"),
    "urdf",
    "baxter.urdf"
)

ik = BaxterIK(urdf_path)

q_current = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0])


q_reference = q_current + np.array([0.2, 0.1, -0.15, 0.1, 0.05, -0.1, 0.15])


for side in ("left", "right"):

    print(f"\n{'=' * 45}")
    print(f"Testing {side.upper()} arm")
    print(f"{'=' * 45}")

    target = ik.position(side, q_reference)
    initial_position = ik.position(side, q_current)

    print("Initial XYZ:", np.round(initial_position, 4))
    print("Target XYZ: ", np.round(target, 4))

    q_sol, success, error, iterations = ik.solve(
        side, target, q_current
    )

    print("\n--- Single IK ---")
    print("Success:", success)
    print("Final error:", error)
    print("Iterations:", iterations)
    print("Joint angles:", np.round(q_sol, 3))

    assert success, f"{side}: single IK failed"
    assert error < 0.003

    candidates = ik.solve_candidates(
        side,
        target,
        q_current,
        num_attempts=50,
        max_solutions=8,
        min_joint_distance=0.25,
        seed=42
    )

    print("\n--- Multi-Solution IK ---")
    print("Number of candidates:", len(candidates))

    lower = ik.limits[side][:, 0]
    upper = ik.limits[side][:, 1]

    for i, c in enumerate(candidates):
        q = c["q"]

        p_actual = ik.position(side, q)
        actual_error = np.linalg.norm(
            p_actual - target
        )

        within_limits = np.all(
            q >= lower - 1e-9
        ) and np.all(
            q <= upper + 1e-9
        )

        print(f"\nCandidate {i + 1}")
        print("q:", np.round(q, 3))
        print("XYZ:", np.round(p_actual, 4))
        print("Error:", round(actual_error, 6))
        print("Joint distance:", round(c["joint_distance"], 3))
        print("Limit margin:", round(c["joint_limit_margin"], 3))
        print("Within limits:", within_limits)

        assert actual_error < 0.003
        assert within_limits

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            distance = np.linalg.norm(
                candidates[i]["q"] - candidates[j]["q"]
            )
            assert distance > 0.25 - 1e-9

    assert len(candidates) >= 1

    print(f"\n{side.upper()} arm checks passed!")

print("\nALL IK CHECKS PASSED")
