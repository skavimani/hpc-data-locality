"""
Run all three data-locality experiments, print a results table, and save
results/results.csv plus one chart per experiment.

Usage (from the project folder):
    python3 benchmarks/run_benchmarks.py           # full run (about 1-3 minutes)
    python3 benchmarks/run_benchmarks.py --quick   # small sizes, a few seconds

Timing method: every version is run several times and we keep the
FASTEST run (the minimum). The minimum is the run least disturbed by
other programs, so it is the fairest number for comparing layouts.
"""

import argparse
import csv
import os
import platform
import sys
import time

import numpy as np

# Make "import locality" work when the script is run from any folder.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from locality import access, containers, particles  # noqa: E402

RESULTS_DIR = os.path.join(ROOT, "results")


def best_time(func, *args, repeats=5):
    """Run func(*args) `repeats` times; return (fastest seconds, result)."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = func(*args)
        best = min(best, time.perf_counter() - t0)
    return best, result


def experiment_containers(sizes, rows):
    print("\nExperiment 1: summing N floats stored in different containers")
    print(f"{'N':>10} {'linked(shuf)':>13} {'linked(seq)':>12} {'list':>9} {'numpy':>9} {'speedup':>9}")
    for n in sizes:
        data = containers.make_data(n)
        values = data.tolist()
        ll_seq = containers.LinkedList(values, shuffle_links=False)
        ll_shuf = containers.LinkedList(values, shuffle_links=True)

        t_shuf, r1 = best_time(containers.sum_linked_list, ll_shuf)
        t_seq, r2 = best_time(containers.sum_linked_list, ll_seq)
        t_list, r3 = best_time(containers.sum_python_list, values)
        t_np, r4 = best_time(containers.sum_numpy, data, repeats=20)
        # All four versions must give the same answer.
        assert np.allclose([r1, r2, r3], r4)

        for name, t in [("linked_shuffled", t_shuf), ("linked_sequential", t_seq),
                        ("python_list", t_list), ("numpy_array", t_np)]:
            rows.append(["E1_containers", name, n, t])
        print(f"{n:>10} {t_shuf*1e3:>11.2f}ms {t_seq*1e3:>10.2f}ms {t_list*1e3:>7.2f}ms "
              f"{t_np*1e3:>7.3f}ms {t_shuf/t_np:>8.0f}x")


def experiment_particles(sizes, rows, dt=0.01):
    print("\nExperiment 2: one particle update step (AoS objects vs. SoA arrays)")
    print(f"{'N':>10} {'AoS':>11} {'SoA':>10} {'speedup':>9}")
    for n in sizes:
        pos, vel, mass = particles.make_state(n)
        aos = particles.to_aos(pos, vel, mass)
        soa = particles.SoA(pos, vel, mass)

        t_aos, ke_aos = best_time(particles.step_aos, aos, dt, repeats=3)
        t_soa, ke_soa = best_time(particles.step_soa, soa, dt, repeats=10)
        # Kinetic energy does not depend on position, so both must agree.
        assert np.isclose(ke_aos, ke_soa)

        rows.append(["E2_particles", "aos_objects", n, t_aos])
        rows.append(["E2_particles", "soa_numpy", n, t_soa])
        print(f"{n:>10} {t_aos*1e3:>9.2f}ms {t_soa*1e3:>8.3f}ms {t_aos/t_soa:>8.0f}x")


def experiment_traversal(sizes, rows):
    print("\nExperiment 3a: n x n matrix, same data, different traversal order")
    print(f"{'n':>6} {'MB':>6} {'row-wise':>10} {'col-wise':>10} {'col fixed':>10} {'col/row':>8}")
    for n in sizes:
        a = access.make_matrix(n)
        t_row, _ = best_time(access.row_sums_rowwise, a)
        t_col, c1 = best_time(access.col_sums_colwise, a)
        t_fix, c2 = best_time(access.col_sums_rowwise, a)
        assert np.allclose(c1, c2)

        rows.append(["E3a_traversal", "row_wise", n, t_row])
        rows.append(["E3a_traversal", "column_wise", n, t_col])
        rows.append(["E3a_traversal", "column_sums_loop_interchange", n, t_fix])
        mb = a.nbytes / 2**20
        print(f"{n:>6} {mb:>6.0f} {t_row*1e3:>8.2f}ms {t_col*1e3:>8.2f}ms "
              f"{t_fix*1e3:>8.2f}ms {t_col/t_row:>7.1f}x")


def experiment_gather(sizes, rows):
    print("\nExperiment 3b: reading an array in sequential vs. random order")
    print(f"{'N':>10} {'MB':>6} {'sequential':>11} {'random':>10} {'slowdown':>9}")
    for n in sizes:
        data = containers.make_data(n)
        seq = access.make_indices(n, shuffled=False)
        rnd = access.make_indices(n, shuffled=True)
        t_seq, r1 = best_time(access.gather_sum, data, seq)
        t_rnd, r2 = best_time(access.gather_sum, data, rnd)
        assert np.isclose(r1, r2)

        rows.append(["E3b_gather", "sequential", n, t_seq])
        rows.append(["E3b_gather", "random", n, t_rnd])
        mb = data.nbytes / 2**20
        print(f"{n:>10} {mb:>6.1f} {t_seq*1e3:>9.2f}ms {t_rnd*1e3:>8.2f}ms {t_rnd/t_seq:>8.1f}x")


def save_csv(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "results.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "version", "size", "seconds"])
        w.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="use small sizes")
    args = parser.parse_args()

    if args.quick:
        e1 = e2 = [10_000, 50_000]
        e3a = [256, 512]
        e3b = [2**16, 2**18]
    else:
        e1 = [10_000, 100_000, 1_000_000]
        e2 = [10_000, 100_000, 1_000_000]
        e3a = [256, 1024, 2048, 4096]
        e3b = [2**14, 2**18, 2**22, 2**24]

    print("Data-locality optimization prototype")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"{platform.system()} {platform.machine()} | CPUs: {os.cpu_count()}")

    rows = []
    experiment_containers(e1, rows)
    experiment_particles(e2, rows)
    experiment_traversal(e3a, rows)
    experiment_gather(e3b, rows)

    path = save_csv(rows)
    print(f"\nSaved {len(rows)} timings to {path}")
    print("Make the charts with:  python3 benchmarks/make_charts.py")


if __name__ == "__main__":
    main()
