"""
Experiment 3 - Access pattern: the SAME data structure read in a
cache-friendly order vs. a cache-unfriendly order.

The study's cp2k example is a non-linear access pattern that wastes
cache lines. Here the data layout never changes - only the ORDER of
access changes - so any time difference comes from locality alone.

3a. Row-wise vs. column-wise traversal of a 2-D NumPy array.
    NumPy stores arrays in row-major (C) order, so one row is contiguous.
    Reading a column jumps n * 8 bytes between elements, so each 64-byte
    cache line gives us only ONE useful value instead of EIGHT.

3b. Sequential vs. random gather from a 1-D array.
    data[idx] with sorted indices streams through memory (the hardware
    prefetcher can guess what comes next). With shuffled indices every
    read may be a cache miss and, for big arrays, a TLB miss too.
"""

import numpy as np


def make_matrix(n, seed=3):
    """An n x n float64 matrix in row-major (C) order."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.random((n, n)))


def row_sums_rowwise(a):
    """Cache-friendly: visit one contiguous row at a time."""
    n = a.shape[0]
    out = np.empty(n)
    for i in range(n):
        out[i] = a[i, :].sum()       # stride = 8 bytes
    return out


def col_sums_colwise(a):
    """Cache-unfriendly: visit one column at a time (strided access)."""
    n = a.shape[1]
    out = np.empty(n)
    for j in range(n):
        out[j] = a[:, j].sum()       # stride = n * 8 bytes
    return out


def col_sums_rowwise(a):
    """The FIX for column sums: same answer as col_sums_colwise, but the
    loop walks rows and adds each row into an accumulator, so memory is
    still read in storage order (this is loop interchange)."""
    out = np.zeros(a.shape[1])
    for i in range(a.shape[0]):
        out += a[i, :]
    return out


def make_indices(n, shuffled, seed=5):
    """Index array 0..n-1, optionally shuffled."""
    idx = np.arange(n, dtype=np.int64)
    if shuffled:
        np.random.default_rng(seed).shuffle(idx)
    return idx


def gather_sum(data, idx):
    """Read data in the order given by idx and add the values."""
    return float(data[idx].sum())
