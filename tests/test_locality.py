"""
Correctness tests: an optimization is only useful if it gives the SAME
answer as the original code. Run with:

    python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from locality import access, containers, particles  # noqa: E402


class TestContainers(unittest.TestCase):
    def setUp(self):
        self.data = containers.make_data(5_000)
        self.values = self.data.tolist()

    def test_linked_list_keeps_every_node(self):
        ll = containers.LinkedList(self.values, shuffle_links=True)
        count, node = 0, ll.head
        while node is not None:
            count += 1
            node = node.next
        self.assertEqual(count, len(self.values))

    def test_all_containers_give_same_sum(self):
        expected = containers.sum_numpy(self.data)
        for shuffle in (False, True):
            ll = containers.LinkedList(self.values, shuffle_links=shuffle)
            self.assertAlmostEqual(containers.sum_linked_list(ll), expected, places=6)
        self.assertAlmostEqual(containers.sum_python_list(self.values), expected, places=6)

    def test_empty_list(self):
        self.assertEqual(containers.LinkedList([]).total(), 0.0)


class TestParticles(unittest.TestCase):
    def test_aos_and_soa_match_after_several_steps(self):
        pos, vel, mass = particles.make_state(2_000)
        aos = particles.to_aos(pos, vel, mass)
        soa = particles.SoA(pos, vel, mass)
        for _ in range(5):
            ke_a = particles.step_aos(aos, 0.01)
            ke_s = particles.step_soa(soa, 0.01)
            self.assertTrue(np.isclose(ke_a, ke_s))
        xs = np.array([p.x for p in aos])
        zs = np.array([p.z for p in aos])
        self.assertTrue(np.allclose(xs, soa.x))
        self.assertTrue(np.allclose(zs, soa.z))

    def test_soa_fields_are_contiguous(self):
        soa = particles.SoA(*particles.make_state(100))
        for field in (soa.x, soa.vx, soa.mass):
            self.assertTrue(field.flags["C_CONTIGUOUS"])


class TestAccess(unittest.TestCase):
    def test_row_and_column_sums(self):
        a = access.make_matrix(64)
        self.assertTrue(np.allclose(access.row_sums_rowwise(a), a.sum(axis=1)))
        self.assertTrue(np.allclose(access.col_sums_colwise(a), a.sum(axis=0)))
        self.assertTrue(np.allclose(access.col_sums_rowwise(a), a.sum(axis=0)))

    def test_gather_order_does_not_change_sum(self):
        data = containers.make_data(10_000)
        seq = access.make_indices(10_000, shuffled=False)
        rnd = access.make_indices(10_000, shuffled=True)
        self.assertFalse(np.array_equal(seq, rnd))
        self.assertAlmostEqual(access.gather_sum(data, seq), access.gather_sum(data, rnd), places=6)


if __name__ == "__main__":
    unittest.main()
