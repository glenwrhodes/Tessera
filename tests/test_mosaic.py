import unittest

import numpy as np

from tessera.mosaic import assemble, match_brute


class MatchTests(unittest.TestCase):
    def test_picks_the_closest_tile(self):
        tiles = np.array([[0, 0, 0], [255, 0, 0], [0, 0, 255], [250, 250, 250]], float)
        cells = np.array([[[10, 5, 0], [200, 30, 20]],
                          [[20, 20, 180], [230, 240, 235]]], float)
        np.testing.assert_array_equal(match_brute(cells, tiles), [[0, 1], [2, 3]])

    def test_ties_go_to_the_lower_index(self):
        tiles = np.array([[0, 0, 0], [100, 0, 0]], float)
        self.assertEqual(match_brute(np.array([[50, 0, 0]], float), tiles)[0], 0)

    def test_matches_a_slow_loop_on_random_data(self):
        rng = np.random.default_rng(7)
        tiles = rng.uniform(0, 255, (50, 3))
        cells = rng.uniform(0, 255, (300, 3))
        slow = [min(range(50), key=lambda j: ((c - tiles[j]) ** 2).sum()) for c in cells]
        np.testing.assert_array_equal(match_brute(cells, tiles, chunk=64), slow)

    def test_no_tiles_raises(self):
        with self.assertRaises(ValueError):
            match_brute(np.zeros((2, 3)), np.zeros((0, 3)))


class AssembleTests(unittest.TestCase):
    def test_tiles_land_in_their_cells(self):
        tiles = np.stack([np.full((4, 4, 3), v, np.uint8) for v in (10, 20, 30)])
        tiles[2, 0, 0] = (1, 2, 3)                      # mark tile 2's corner
        choice = np.array([[0, 1, 2], [2, 2, 0]])
        out = assemble(tiles, choice)
        self.assertEqual(out.shape, (8, 12, 3))
        self.assertEqual(out[0, 4, 0], 20)              # row 0, col 1 -> tile 1
        np.testing.assert_array_equal(out[0, 8], (1, 2, 3))   # row 0, col 2 corner
        np.testing.assert_array_equal(out[4, 0], (1, 2, 3))   # row 1, col 0 corner
        np.testing.assert_array_equal(out[4:8, 8:12], tiles[0])


if __name__ == "__main__":
    unittest.main()
