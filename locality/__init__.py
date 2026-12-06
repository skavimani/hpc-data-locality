"""
locality: a small prototype that shows how DATA LOCALITY optimization
speeds up data structures in Python.

Data locality means keeping the data a program uses next to each other
in memory, and reading it in the same order it is stored. The CPU cache
loads memory in 64-byte "cache lines", so data that sits close together
is fetched together and the program waits less for RAM.

The package has three small modules, one per experiment:

    containers.py  - linked list (pointer chasing) vs. Python list vs. NumPy array
    particles.py   - Array of Structures (AoS) vs. Structure of Arrays (SoA)
    access.py      - row-wise vs. column-wise and sequential vs. random access

Author: Soundarya Kavimani
Course: MSCS-532 Algorithms and Data Structures - Final Project Part 1
"""

__all__ = ["containers", "particles", "access"]
