"""
Experiment 1 - Container layout: linked list vs. contiguous arrays.

The empirical study (Azad et al., 2023) reports real HPC fixes where a
linked list was replaced by a contiguous container (for example,
std::list -> std::vector in CGAL, and std::forward_list in TileDB).
This module rebuilds that idea in Python.

We store the same N numbers in four ways and add them up:

1. LinkedList (sequential links)  - each value lives in its own Node
   object; to reach the next value we follow a pointer.
2. LinkedList (shuffled links)    - same nodes, but the "next" pointers
   jump around memory in random order. This imitates a linked list whose
   nodes were allocated at different times (a fragmented heap).
3. Python list                    - one contiguous block of pointers to
   float objects.
4. NumPy array                    - one contiguous block of raw 8-byte
   doubles. This has the best locality and lets NumPy use SIMD.
"""

import random

import numpy as np


class Node:
    """One element of a singly linked list.

    __slots__ stops Python from giving every node its own dictionary,
    which keeps each node small.
    """

    __slots__ = ("value", "next")

    def __init__(self, value):
        self.value = value
        self.next = None


class LinkedList:
    """A minimal singly linked list (only what the experiment needs)."""

    def __init__(self, values, shuffle_links=False, seed=42):
        """Build the list from `values`.

        If shuffle_links is True, the nodes are first created in order
        (so they sit roughly side by side in memory) and then linked in
        a random order. Walking the list then jumps around memory, which
        is the worst case for the CPU cache.
        """
        nodes = [Node(v) for v in values]
        order = list(range(len(nodes)))
        if shuffle_links:
            random.Random(seed).shuffle(order)

        self.head = None
        prev = None
        for idx in order:
            node = nodes[idx]
            if prev is None:
                self.head = node
            else:
                prev.next = node
            prev = node
        self.size = len(nodes)

    def total(self):
        """Add up every value by following the next pointers."""
        s = 0.0
        node = self.head
        while node is not None:
            s += node.value
            node = node.next
        return s


def make_data(n, seed=7):
    """Return n random floats as a NumPy array (the same data for every test)."""
    rng = np.random.default_rng(seed)
    return rng.random(n)


def sum_linked_list(linked):
    """Baseline: pointer chasing through a linked list."""
    return linked.total()


def sum_python_list(values):
    """Contiguous array of pointers, summed with a plain Python loop."""
    s = 0.0
    for v in values:
        s += v
    return s


def sum_numpy(arr):
    """Optimized: contiguous raw doubles, summed by NumPy's C/SIMD loop."""
    return float(arr.sum())
