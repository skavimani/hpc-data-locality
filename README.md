# Data-Locality Optimization for Data Structures in Python

MSCS-532 Algorithms and Data Structures, Final Project Part 1
Author: Soundarya Kavimani

This prototype demonstrates **data-locality optimization**, the most common
fix strategy in *An Empirical Study of High Performance Computing (HPC)
Performance Bugs* (Azad et al., 2023, MSR). It compares cache-unfriendly and
cache-friendly versions of the same data structures and checks that both
versions return the same answer.

## Experiments

| # | Baseline (poor locality) | Optimized (good locality) | Module |
|---|---|---|---|
| 1 | Linked list (pointer chasing, shuffled links) | Contiguous NumPy array | `locality/containers.py` |
| 2 | Array of Structures: list of `Particle` objects | Structure of Arrays: one NumPy array per field | `locality/particles.py` |
| 3a | Column-wise traversal of a row-major matrix | Row-wise traversal / loop interchange | `locality/access.py` |
| 3b | Random-order gather | Sequential-order gather | `locality/access.py` |

## Project layout

```
hpc-data-locality/
├── locality/            # the prototype package
│   ├── containers.py
│   ├── particles.py
│   └── access.py
├── benchmarks/
│   ├── run_benchmarks.py   # times every version, writes results/results.csv
│   └── make_charts.py      # draws the PNG charts in results/
├── tests/
│   └── test_locality.py    # 7 correctness tests (unittest)
├── results/                # CSV, console output and charts
└── requirements.txt
```

## How to run

Requires Python 3.9+ with NumPy and Matplotlib.

```bash
pip3 install -r requirements.txt
python3 -m unittest discover -s tests -v      # correctness tests
python3 benchmarks/run_benchmarks.py          # full benchmark (under a minute)
python3 benchmarks/run_benchmarks.py --quick  # fast version
python3 benchmarks/make_charts.py             # charts in results/
```

## Sample results (Intel Mac, macOS x86-64, 12 CPUs, Python 3.12, NumPy 2.5)

| Experiment | Size | Baseline | Optimized | Speedup |
|---|---|---|---|---|
| 1. Sum of floats | 1,000,000 | 203.1 ms (shuffled linked list) | 0.28 ms (NumPy) | ~725x |
| 2. Particle step | 1,000,000 | 216.2 ms (AoS) | 12.9 ms (SoA) | ~17x |
| 3a. Column sums | 4096 x 4096 | 404.5 ms (column-wise) | 12.3 ms (loop interchange) | ~33x |
| 3b. Array gather | 16.8 M | 420.3 ms (random) | 45.9 ms (sequential) | ~9.2x |

Timings change from machine to machine; the trends stay the same.

## Reference

Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An empirical study of
high performance computing (HPC) performance bugs. *2023 IEEE/ACM 20th
International Conference on Mining Software Repositories (MSR)*, 194–206.
https://doi.org/10.1109/MSR59073.2023.00037
