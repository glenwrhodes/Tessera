import unittest

import numpy as np

from tessera.kdtree import KDTree, smallest_k
from tessera.mosaic import k_nearest_brute


def assert_same(test, a, b):
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


class TreeShapeTests(unittest.TestCase):
    def test_leaves_are_small_and_cover_every_point_once(self):
        pts = np.random.default_rng(1).uniform(0, 255, (1000, 3))
        tree = KDTree(pts, leaf_size=10)
        leaves = np.flatnonzero(tree.left < 0)
        sizes = tree.end[leaves] - tree.start[leaves]
        self.assertTrue(np.all(sizes <= 10) and np.all(sizes >= 1))
        self.assertEqual(sizes.sum(), 1000)
        np.testing.assert_array_equal(np.sort(tree.order), np.arange(1000))

    def test_every_box_holds_its_points(self):
        pts = np.random.default_rng(2).uniform(0, 255, (300, 3))
        tree = KDTree(pts, leaf_size=4)
        for node in range(tree.node_count):
            box = tree.sorted_points[tree.start[node]:tree.end[node]]
            self.assertTrue(np.all(box >= tree.lo[node]) and np.all(box <= tree.hi[node]))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            KDTree(np.zeros((0, 3)))


class TreeSearchTests(unittest.TestCase):
    def test_same_as_brute_on_random_colours(self):
        rng = np.random.default_rng(3)
        pts, cells = rng.uniform(0, 255, (2000, 3)), rng.uniform(0, 255, (30, 40, 3))
        for leaf in (1, 4, 16, 64):
            for seed_up in (0, 1, 2):
                tree = KDTree(pts, leaf_size=leaf, seed_up=seed_up)
                for k in (1, 7, 32):
                    assert_same(self, tree.query(cells, k, chunk=500),
                                k_nearest_brute(cells, pts, k))

    def test_same_as_brute_with_many_exact_ties(self):
        rng = np.random.default_rng(4)
        pts = rng.integers(0, 4, (500, 3)).astype(float) * 60      # only 64 distinct colours
        cells = rng.integers(0, 7, (200, 3)).astype(float) * 30
        tree = KDTree(pts, leaf_size=8)
        for k in (1, 5, 40):
            want = k_nearest_brute(cells, pts, k)
            assert_same(self, tree.query(cells, k), want)
            assert_same(self, tree.query_simple(cells, k), want)

    def test_textbook_search_matches_too(self):
        rng = np.random.default_rng(5)
        pts, cells = rng.uniform(0, 255, (400, 3)), rng.uniform(0, 255, (60, 3))
        assert_same(self, KDTree(pts).query_simple(cells, 9), k_nearest_brute(cells, pts, 9))

    def test_all_points_identical(self):
        pts = np.full((100, 3), 50.0)
        idx, dist = KDTree(pts, leaf_size=4).query(np.array([[0.0, 0, 0]]), 5)
        np.testing.assert_array_equal(idx[0], [0, 1, 2, 3, 4])
        np.testing.assert_allclose(dist[0], np.sqrt(3 * 50 ** 2))

    def test_k_is_capped_and_single_point_works(self):
        idx, _ = KDTree(np.array([[1.0, 2, 3]])).query(np.zeros((4, 3)), 10)
        self.assertEqual(idx.shape, (4, 1))
        self.assertTrue(np.all(idx == 0))


class TraceTests(unittest.TestCase):
    def test_trace_reaches_the_same_answer_as_query(self):
        rng = np.random.default_rng(6)
        pts = rng.uniform(0, 255, (800, 3))
        tree = KDTree(pts)
        for q in rng.uniform(0, 255, (50, 3)):
            tr = tree.trace(q, 32)
            i, d = tree.query(q[None], 32)
            np.testing.assert_array_equal(tr.ids, i[0])
            np.testing.assert_array_equal(tr.dists, d[0])

    def test_trace_stages_are_consistent(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(0, 255, (800, 3))
        tree = KDTree(pts)
        tr = tree.trace(np.array([200.0, 30, 30]), 32)
        size = tree.end - tree.start
        self.assertEqual(tr.path[0], 0)
        self.assertTrue(size[tr.path[-1]] >= 32)
        self.assertEqual(tr.seed_measured, size[tr.seed])
        self.assertEqual(tr.leaf_measured, sum(size[n] for n in tr.leaves))
        self.assertLess(tr.measured, 800)
        for level in tr.levels:
            for node, inside in level:
                self.assertEqual(inside, tree._box_d2(node, tr.cell) <= tr.radius ** 2 + 1e-9)
        # Every one of the k closest lies in a surviving leaf, inside the radius.
        self.assertTrue(np.all(tr.dists <= tr.radius + 1e-9))
        in_leaves = set(np.concatenate([tree.order[tree.start[n]:tree.end[n]] for n in tr.leaves]))
        self.assertTrue(set(tr.ids.tolist()) <= in_leaves)


class SmallestKTests(unittest.TestCase):
    def test_ties_at_the_cut_go_to_lower_ids(self):
        d2 = np.array([[5.0, 1.0, 5.0, 5.0, np.inf, 0.5]])
        ids = np.array([[9, 3, 2, 7, 99, 4]])
        got_ids, got_d2 = smallest_k(d2, ids, 3)
        np.testing.assert_array_equal(got_ids, [[4, 3, 2]])
        np.testing.assert_array_equal(got_d2, [[0.5, 1.0, 5.0]])


if __name__ == "__main__":
    unittest.main()
