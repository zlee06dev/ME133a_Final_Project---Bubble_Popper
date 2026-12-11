import sys, os, argparse, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'bubble_ik'))

from bubble_ik.dual_ik import BaxterDualIK, WEIGHTS, PREFERRED, SPHERE_TOL

JOINT_NAMES = ("s0", "s1", "e0", "e1", "w0", "w1", "w2")

URDF = os.path.join(os.path.dirname(__file__), '..', '..', 'baxter', 'baxter_description', 'urdf', 'baxter.urdf')

Q_INITIAL = np.array([0.0, -0.5, 0.0, 0.8, 0.0, 0.4, 0.0])

X_RANGE = (0.3, 1.0)
Y_RANGE = (-0.5, 0.5)
Z_RANGE = (0.0, 1.5)
G_BUBBLE = 0.02
T_REACT = 2.0


def run_grid(dual, radius, nx=5, ny=5, nz=4):
    results = []
    q_left = Q_INITIAL.copy()
    q_right = Q_INITIAL.copy()

    xs = np.linspace(*X_RANGE, nx)
    ys = np.linspace(*Y_RANGE, ny)
    zs = np.linspace(max(Z_RANGE[0], 0.1), Z_RANGE[1], nz)

    total = nx * ny * nz
    done = 0

    for x in xs:
        for y in ys:
            for z in zs:
                center = np.array([x, y, z])
                h_lower = 0.0
                h_upper = max(z - 0.5 * G_BUBBLE * T_REACT**2, h_lower)
                # radius = rng.uniform(0.05, 0.10)

                t0 = time.perf_counter()
                result = dual.solve(center, radius, q_left, q_right,
                                    h_lower=h_lower, h_upper=h_upper)
                dt = time.perf_counter() - t0

                done += 1
                entry = {
                    'x': x, 'y': y, 'z': z, 'radius': radius,
                    'h_lower': h_lower, 'h_upper': h_upper,
                    'success': result is not None, 'solve_time': dt,
                }

                if result is not None:
                    costs = result['cost_components']
                    entry.update({
                        'cost_total': result['cost'],
                        'cost_before': result['cost_before'],
                        'cost_posture': costs[0],
                        'cost_midpoint': costs[1],
                        'cost_injured': costs[2],
                        'cost_healthy': costs[3],
                        'cost_height': costs[4],
                        'cost_crossing': costs[5],
                        'status': result['secondary_status'],
                        'error': result['error'],
                        'midpoint_ratio': result['midpoint_ratio'],
                        'crossed': result['crossed'],
                        'bubble_height': result['bubble_height'],
                        'cost_improvement': result['cost_before'] - result['cost'],
                    })

                    q14 = result['q']
                    for i, name in enumerate(JOINT_NAMES):
                        entry[f'L_{name}'] = float(q14[i])
                        entry[f'R_{name}'] = float(q14[i + 7])

                    pref_tiled = np.tile(PREFERRED, (2, 1))
                    outside = np.sum((q14 < pref_tiled[:, 0]) | (q14 > pref_tiled[:, 1]))
                    entry['joints_outside_preferred'] = int(outside)
                    at_limit = np.sum(
                        (np.abs(q14 - dual.limits[:, 0]) < 0.01) |
                        (np.abs(q14 - dual.limits[:, 1]) < 0.01))
                    entry['joints_at_limit'] = int(at_limit)

                results.append(entry)

                if done % 10 == 0 or done == total:
                    print(f"  [{done}/{total}]", end='\r')

    print()
    return results


def run_sequential(dual, radius, nx=5, ny=5, nz=4, seed=42):
    xs = np.linspace(*X_RANGE, nx)
    ys = np.linspace(*Y_RANGE, ny)
    zs = np.linspace(max(Z_RANGE[0], 0.1), Z_RANGE[1], nz)
    points = [(x, y, z) for x in xs for y in ys for z in zs]

    rng = np.random.default_rng(seed)
    rng.shuffle(points)

    results = []
    q_left = Q_INITIAL.copy()
    q_right = Q_INITIAL.copy()
    resets = 0
    total = len(points)

    for done, (x, y, z) in enumerate(points, 1):
        center = np.array([x, y, z])
        h_lower = 0.0
        h_upper = max(z - 0.5 * G_BUBBLE * T_REACT**2, h_lower)
        q_prev = np.r_[q_left, q_right].copy()

        t0 = time.perf_counter()
        result = dual.solve(center, radius, q_left, q_right,
                            h_lower=h_lower, h_upper=h_upper)
        dt = time.perf_counter() - t0

        entry = {
            'x': x, 'y': y, 'z': z, 'radius': radius,
            'h_lower': h_lower, 'h_upper': h_upper,
            'success': result is not None, 'solve_time': dt,
            'seq_index': done - 1,
        }

        if result is not None:
            q14 = result['q']
            entry['transition_dist'] = float(np.linalg.norm(q14 - q_prev))
            costs = result['cost_components']
            entry.update({
                'cost_total': result['cost'],
                'cost_before': result['cost_before'],
                'cost_posture': costs[0],
                'cost_midpoint': costs[1],
                'cost_injured': costs[2],
                'cost_healthy': costs[3],
                'cost_height': costs[4],
                'cost_crossing': costs[5],
                'status': result['secondary_status'],
                'error': result['error'],
                'midpoint_ratio': result['midpoint_ratio'],
                'crossed': result['crossed'],
                'bubble_height': result['bubble_height'],
                'cost_improvement': result['cost_before'] - result['cost'],
            })

            for i, name in enumerate(JOINT_NAMES):
                entry[f'L_{name}'] = float(q14[i])
                entry[f'R_{name}'] = float(q14[i + 7])

            pref_tiled = np.tile(PREFERRED, (2, 1))
            outside = np.sum((q14 < pref_tiled[:, 0]) | (q14 > pref_tiled[:, 1]))
            entry['joints_outside_preferred'] = int(outside)
            at_limit = np.sum(
                (np.abs(q14 - dual.limits[:, 0]) < 0.01) |
                (np.abs(q14 - dual.limits[:, 1]) < 0.01))
            entry['joints_at_limit'] = int(at_limit)

            q_left, q_right = result['q_left'].copy(), result['q_right'].copy()
        else:
            entry['transition_dist'] = None
            q_left, q_right = Q_INITIAL.copy(), Q_INITIAL.copy()
            resets += 1

        results.append(entry)

        if done % 10 == 0 or done == total:
            print(f"  [{done}/{total}]", end='\r')

    print()
    print(f"  Resets to home: {resets}")
    return results


def print_summary(results):
    total = len(results)
    successes = [r for r in results if r['success']]
    failures = [r for r in results if not r['success']]
    n_ok = len(successes)

    sequential = any('seq_index' in r for r in results)

    print(f"\n{'='*60}")
    print(f"  {'SEQUENTIAL' if sequential else 'GRID'} TEST SUMMARY")
    print(f"{'='*60}")
    print(f"  Total cases:   {total}")
    print(f"  Success:       {n_ok} ({100*n_ok/total:.1f}%)")
    print(f"  Failed:        {len(failures)} ({100*len(failures)/total:.1f}%)")

    if failures:
        xs = [r['x'] for r in failures]
        ys = [r['y'] for r in failures]
        zs = [r['z'] for r in failures]
        print(f"  Failure region: x=[{min(xs):.2f},{max(xs):.2f}] "
              f"y=[{min(ys):.2f},{max(ys):.2f}] z=[{min(zs):.2f},{max(zs):.2f}]")

    if not successes:
        print("  No successful solves — check URDF path and primary solver params")
        return

    print(f"\n--- Timing ---")
    times = [r['solve_time'] for r in successes]
    print(f"  Mean: {np.mean(times)*1000:.0f} ms   "
          f"Max: {np.max(times)*1000:.0f} ms   "
          f"Min: {np.min(times)*1000:.0f} ms")

    print(f"\n--- Secondary Status ---")
    statuses = {}
    for r in successes:
        s = r['status']
        statuses[s] = statuses.get(s, 0) + 1
    for s, count in sorted(statuses.items(), key=lambda x: -x[1]):
        print(f"  {s:30s} {count:4d} ({100*count/n_ok:.1f}%)")

    print(f"\n--- Cost Components (mean / max over successful) ---")
    names = ['posture', 'midpoint', 'injured', 'healthy', 'height', 'crossing']
    for i, name in enumerate(names):
        key = f'cost_{name}'
        vals = [r[key] for r in successes]
        print(f"  [{i+1}] {name:12s}  w={WEIGHTS[i]:.1f}  "
              f"mean={np.mean(vals):.4f}  max={np.max(vals):.4f}  "
              f"zero={sum(1 for v in vals if v < 1e-8):d}/{n_ok}")

    print(f"\n--- Key Flags ---")
    crossed = sum(1 for r in successes if r['crossed'])
    print(f"  Crossed:                {crossed}/{n_ok} ({100*crossed/n_ok:.1f}%)")

    mr = [r['midpoint_ratio'] for r in successes]
    print(f"  Midpoint ratio:         mean={np.mean(mr):.3f}  max={np.max(mr):.3f}")

    errs = [r['error'] for r in successes]
    print(f"  Sphere error:           mean={np.mean(errs):.2e}  max={np.max(errs):.2e}")

    outside = [r['joints_outside_preferred'] for r in successes]
    print(f"  Joints outside pref:    mean={np.mean(outside):.1f}  max={max(outside)}")

    at_lim = [r['joints_at_limit'] for r in successes]
    print(f"  Joints at hard limit:   mean={np.mean(at_lim):.1f}  max={max(at_lim)}")

    impr = [r['cost_improvement'] for r in successes]
    print(f"  Cost improvement:       mean={np.mean(impr):.3f}  max={np.max(impr):.3f}")

    tdists = [r['transition_dist'] for r in successes if r.get('transition_dist') is not None]
    if tdists:
        print(f"\n--- Transition Distance (joint-space norm) ---")
        print(f"  Mean: {np.mean(tdists):.3f} rad   "
              f"Max: {np.max(tdists):.3f} rad   "
              f"Min: {np.min(tdists):.3f} rad")

    if sequential:
        resets = sum(1 for r in results if not r['success'])
        print(f"  Resets to home:         {resets}/{total}")
        consec_fail = 0
        max_consec = 0
        for r in results:
            if not r['success']:
                consec_fail += 1
                max_consec = max(max_consec, consec_fail)
            else:
                consec_fail = 0
        print(f"  Max consecutive fails:  {max_consec}")

    print(f"\n--- Worst 5 by total cost ---")
    worst = sorted(successes, key=lambda r: -r['cost_total'])[:5]
    for r in worst:
        print(f"  ({r['x']:.2f}, {r['y']:.2f}, {r['z']:.2f})  "
              f"cost={r['cost_total']:.3f}  status={r['status']}  "
              f"crossed={r['crossed']}  mr={r['midpoint_ratio']:.3f}")

    print()


def write_csv(results, path):
    import csv
    if not results:
        return
    keys = list(dict.fromkeys(k for r in results for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(results)
    print(f"Results written to {path}")


def main():
    parser = argparse.ArgumentParser(description='Grid test for dual-arm IK')
    parser.add_argument('--radius', type=float, default=0.075)
    parser.add_argument('--nx', type=int, default=5)
    parser.add_argument('--ny', type=int, default=5)
    parser.add_argument('--nz', type=int, default=4)
    parser.add_argument('--csv', type=str, default=None)
    parser.add_argument('--sequential', action='store_true',
                        help='Chain solves sequentially (output q feeds next input)')
    parser.add_argument('--seed', type=int, default=42,
                        help='RNG seed for sequential shuffle order')
    args = parser.parse_args()

    urdf = os.path.abspath(URDF)
    if not os.path.exists(urdf):
        print(f"URDF not found: {urdf}")
        sys.exit(1)

    print(f"Loading URDF: {urdf}")
    dual = BaxterDualIK(urdf)

    n_points = args.nx * args.ny * args.nz
    if args.sequential:
        print(f"Running {n_points} points sequentially (seed={args.seed}), radius={args.radius}")
        results = run_sequential(dual, args.radius, args.nx, args.ny, args.nz, seed=args.seed)
    else:
        print(f"Running {args.nx}x{args.ny}x{args.nz} grid, radius={args.radius}")
        results = run_grid(dual, args.radius, args.nx, args.ny, args.nz)

    print_summary(results)

    if args.csv:
        write_csv(results, args.csv)


if __name__ == '__main__':
    main()
