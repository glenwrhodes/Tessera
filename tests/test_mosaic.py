import unittest

import numpy as np

from tessera.mosaic import (assemble, color_error, k_nearest_brute, match_brute,
                            near_repeats, pick_spread)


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


class NearestAndSpreadTests(unittest.TestCase):
    def test_k_nearest_matches_a_full_sort(self):
        rng = np.random.default_rng(3)
        tiles = rng.uniform(0, 255, (60, 3))
        cells = rng.uniform(0, 255, (5, 7, 3))
        idx, dist = k_nearest_brute(cells, tiles, 6, chunk=8)
        self.assertEqual(idx.shape, (5, 7, 6))
        d = np.sqrt(((cells[..., None, :] - tiles) ** 2).sum(-1))
        np.testing.assert_array_equal(idx, np.argsort(d, axis=-1)[..., :6])
        np.testing.assert_allclose(dist, np.sort(d, axis=-1)[..., :6])
        np.testing.assert_array_equal(idx[..., 0], match_brute(cells, tiles))

    def test_k_is_capped_at_the_tile_count(self):
        idx, _ = k_nearest_brute(np.zeros((2, 3)), np.array([[9, 9, 9], [1, 1, 1]], float), 10)
        np.testing.assert_array_equal(idx, [[1, 0], [1, 0]])

    def test_radius_zero_is_closest_only(self):
        cand = np.random.default_rng(0).integers(0, 5, (4, 4, 3))
        choice, fallbacks = pick_spread(cand, 0)
        np.testing.assert_array_equal(choice, cand[..., 0])
        self.assertEqual(fallbacks, 0)

    def test_flat_area_gets_no_twins_within_radius(self):
        greys = np.repeat(np.arange(0, 256, 4, dtype=float)[:, None], 3, axis=1)
        for radius in (1, 2, 3):
            k = 2 * radius * (radius + 1) + 1          # just enough
            cand, _ = k_nearest_brute(np.full((12, 15, 3), 100.0), greys, k)
            choice, fallbacks = pick_spread(cand, radius)
            self.assertEqual(fallbacks, 0)
            self.assertEqual(near_repeats(choice, radius), 0)
            self.assertGreater(near_repeats(cand[..., 0], radius), 0)

    def test_too_few_choices_falls_back_to_closest(self):
        cand = np.zeros((2, 2, 1), np.intp)           # only tile 0 on offer
        choice, fallbacks = pick_spread(cand, 1)
        self.assertEqual(fallbacks, 3)
        self.assertTrue(np.all(choice == 0))

    def test_slack_breaks_the_spread_but_never_touches(self):
        cand = np.tile(np.arange(7), (1, 6, 1))                   # every cell: 0, 1, 2, ...
        dists = np.tile([0.0, 1, 50, 51, 52, 53, 54], (1, 6, 1))  # tiles 2+ are much worse
        strict, _ = pick_spread(cand, 3)
        np.testing.assert_array_equal(strict, [[0, 1, 2, 3, 0, 1]])   # 0 is 4 cells back
        loose, _ = pick_spread(cand, 3, dists, slack=10)
        np.testing.assert_array_equal(loose, [[0, 1, 0, 1, 0, 1]])
        self.assertEqual(near_repeats(loose, 1), 0)
        wide, _ = pick_spread(cand, 3, dists, slack=100)          # never worth breaking
        np.testing.assert_array_equal(wide, strict)

    def test_near_repeats_counts_both_cells_of_a_pair(self):
        choice = np.arange(16).reshape(4, 4)
        self.assertEqual(near_repeats(choice, 3), 0)
        choice[3, 3] = choice[2, 2]                    # diagonal neighbours
        self.assertEqual(near_repeats(choice, 1), 2)
        choice[0, 0] = choice[2, 2]                    # two cells away from [2, 2]
        self.assertEqual(near_repeats(choice, 1), 2)
        self.assertEqual(near_repeats(choice, 2), 3)

    def test_color_error(self):
        cells = np.array([[[0, 0, 0], [3, 4, 0]]], float)
        tiles = np.array([[0, 0, 0]], float)
        np.testing.assert_allclose(color_error(cells, tiles, np.zeros((1, 2), int)), [[0, 5]])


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
