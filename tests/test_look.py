import unittest

import numpy as np

from tessera.look import GROUT_COLOR, style_tiles, tile_alpha, tile_shading


class LookTests(unittest.TestCase):
    def test_alpha_is_grout_at_edges_and_corners(self):
        a = tile_alpha(32, 1)
        self.assertEqual(a[16, 16], 1.0)
        self.assertEqual(a[0, 16], 0.0)            # grout line
        self.assertEqual(a[0, 0], 0.0)             # corner
        self.assertLess(a[1, 1], 0.5)              # rounded, softened edge
        self.assertTrue(0 < a.mean() < 1)

    def test_shading_is_lit_from_the_top_left(self):
        s = tile_shading(32, 1)
        self.assertGreater(s[1, 16], 0.5)          # top edge light
        self.assertGreater(s[16, 1], 0.5)          # left edge light
        self.assertLess(s[30, 16], -0.5)           # bottom edge dark
        self.assertLess(s[16, 30], -0.5)           # right edge dark
        self.assertEqual(s[16, 16], 0.0)           # flat middle
        self.assertAlmostEqual(s.sum(), 0.0, delta=1e-6)   # light and dark balance

    def test_style_keeps_colours_and_adds_dark_grout(self):
        tiles = np.full((2, 32, 32, 3), (120, 60, 200), np.uint8)
        out = style_tiles(tiles)
        self.assertEqual(out.shape, tiles.shape)
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[0, 16, 16], (120, 60, 200))   # no tint
        np.testing.assert_array_equal(out[0, 0, 16], GROUT_COLOR)
        face = tile_alpha(32, 1) == 1
        np.testing.assert_allclose(out[0][face].mean(axis=0), (120, 60, 200), atol=1.0)


if __name__ == "__main__":
    unittest.main()
