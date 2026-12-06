"""
Experiment 2 - Array of Structures (AoS) vs. Structure of Arrays (SoA).

Many projects in the empirical study are molecular-dynamics codes
(LAMMPS, GROMACS, OpenMM). Their core loop moves particles:

    position = position + velocity * dt

and then computes the kinetic energy  0.5 * m * (vx^2 + vy^2 + vz^2).

AoS layout (baseline): a list of Particle objects. Each object holds
x, y, z, vx, vy, vz, mass. The objects are scattered on the heap, and
every field access goes through a pointer.

SoA layout (optimized): one NumPy array per field (all x values together,
all y values together, ...). A loop over "all x values" reads one
contiguous block of memory - perfect spatial locality - and NumPy can
process several values per CPU instruction (SIMD).
"""

import numpy as np


class Particle:
    """AoS element: one particle with all of its fields together."""

    __slots__ = ("x", "y", "z", "vx", "vy", "vz", "mass")

    def __init__(self, x, y, z, vx, vy, vz, mass):
        self.x, self.y, self.z = x, y, z
        self.vx, self.vy, self.vz = vx, vy, vz
        self.mass = mass


def make_state(n, seed=11):
    """Create the same random particle data as plain NumPy arrays."""
    rng = np.random.default_rng(seed)
    pos = rng.random((3, n))            # x, y, z in [0, 1)
    vel = rng.standard_normal((3, n))   # vx, vy, vz
    mass = rng.uniform(1.0, 2.0, n)
    return pos, vel, mass


def to_aos(pos, vel, mass):
    """Build the AoS version: a Python list of Particle objects."""
    return [
        Particle(float(pos[0, i]), float(pos[1, i]), float(pos[2, i]),
                 float(vel[0, i]), float(vel[1, i]), float(vel[2, i]),
                 float(mass[i]))
        for i in range(mass.size)
    ]


class SoA:
    """SoA version: one contiguous NumPy array per field."""

    def __init__(self, pos, vel, mass):
        # .copy() + np.ascontiguousarray make sure each field is its own
        # tightly packed block of float64 values.
        self.x = np.ascontiguousarray(pos[0]).copy()
        self.y = np.ascontiguousarray(pos[1]).copy()
        self.z = np.ascontiguousarray(pos[2]).copy()
        self.vx = np.ascontiguousarray(vel[0]).copy()
        self.vy = np.ascontiguousarray(vel[1]).copy()
        self.vz = np.ascontiguousarray(vel[2]).copy()
        self.mass = np.ascontiguousarray(mass).copy()


def step_aos(particles, dt):
    """Baseline: move every particle, one object at a time; return kinetic energy."""
    ke = 0.0
    for p in particles:
        p.x += p.vx * dt
        p.y += p.vy * dt
        p.z += p.vz * dt
        ke += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz)
    return ke


def step_soa(s, dt):
    """Optimized: the same update on whole contiguous arrays at once.

    The in-place operators (+=, out=) avoid making temporary copies,
    which is the "pre-allocation / avoid repeated allocation" fix that
    the study also lists under memory management.
    """
    s.x += s.vx * dt
    s.y += s.vy * dt
    s.z += s.vz * dt
    v2 = s.vx * s.vx
    v2 += s.vy * s.vy
    v2 += s.vz * s.vz
    return float(0.5 * np.dot(s.mass, v2))
