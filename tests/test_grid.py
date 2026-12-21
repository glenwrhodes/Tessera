import unittest

import numpy as np

from tessera.grid import cell_averages, cell_box, cell_size_for, paint_cells


class GridTests(unittest.TestCase):
    def test_cell_size_for(self):
        self.assertEqual(cell_size_for(1536, 60), 26)
        self.assertEqual(cell_size_for(10, 100), 1)

    def test_uniform_picture_averages_to_its_colour(self):
        pixels = np.full((40, 60, 3), (10, 20, 30), np.uint8)
        avg = cell_averages(pixels, 10)
        self.assertEqual(avg.shape, (4, 6, 3))
        np.testing.assert_allclose(avg, np.broadcast_to([10, 20, 30], avg.shape))

    def test_each_cell_gets_its_own_mean(self):
        pixels = np.zeros((2, 4, 3), np.uint8)
        pixels[:, 2:] = 200          # right cell white-ish
        pixels[0, 0] = 100           # one bright pixel in the left cell
        avg = cell_averages(pixels, 2)
        np.testing.assert_allclose(avg[0, 0], [25, 25, 25])
        np.testing.assert_allclose(avg[0, 1], [200, 200, 200])

    def test_leftover_edges_are_cropped_evenly(self):
        pixels = np.zeros((10, 13, 3), np.uint8)
        pixels[:, 0] = 255           # left edge column is trimmed away
        pixels[:, -2:] = 255         # right two columns are trimmed away
        avg = cell_averages(pixels, 5)
        self.assertEqual(avg.shape, (2, 2, 3))
        self.assertTrue(np.all(avg == 0))

    def test_cell_box_matches_cell_averages(self):
        pixels = np.zeros((10, 13, 3), np.uint8)
        x0, y0, x1, y1 = cell_box(10, 13, 5, 1, 1)
        self.assertEqual((x0, y0, x1, y1), (6, 5, 11, 10))
        pixels[y0:y1, x0:x1] = 200
        avg = cell_averages(pixels, 5)
        self.assertEqual(avg[1, 1, 0], 200)
        self.assertEqual(avg.sum(), 600)
        with self.assertRaises(IndexError):
            cell_box(10, 13, 5, 2, 0)

    def test_too_small_picture_raises(self):
        with self.assertRaises(ValueError):
            cell_averages(np.zeros((3, 3, 3), np.uint8), 5)

    def test_paint_then_average_round_trips(self):
        colors = np.random.default_rng(1).integers(0, 256, (3, 5, 3)).astype(float)
        painted = paint_cells(colors, 7)
        self.assertEqual(painted.shape, (21, 35, 3))
        self.assertEqual(painted.dtype, np.uint8)
        np.testing.assert_allclose(cell_averages(painted, 7), colors)


if __name__ == "__main__":
    unittest.main()
