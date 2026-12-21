import unittest

import numpy as np

from tessera.viewport import MosaicView


def noisy_tiles(n=12, size=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8)


class ViewportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.choice = rng.integers(0, 12, (20, 30))
        self.view = MosaicView(self.choice, noisy_tiles())

    def test_copy_sizes_and_choice_of_copy(self):
        self.assertEqual(self.view.sizes, [64, 32, 16, 8])
        self.assertEqual(self.view.level_for(5), 8)
        self.assertEqual(self.view.level_for(16), 16)
        self.assertEqual(self.view.level_for(16.5), 32)
        self.assertEqual(self.view.level_for(300), 64)
        self.assertEqual(self.view.full_size, (30 * 64, 20 * 64))

    def test_grout_fades_in_with_zoom(self):
        self.assertEqual(self.view.grout_alpha(6), 0.0)
        self.assertEqual(self.view.grout_alpha(60), 1.0)
        self.assertTrue(0 < self.view.grout_alpha(30) < 1)

    def test_whole_view_draws_every_tile_and_leaves_margins(self):
        z = self.view.fit_zoom(400, 300)
        im, info = self.view.render(15, 10, z, 400, 300)
        self.assertEqual(im.size, (400, 300))
        self.assertEqual(info["tiles"], 600)
        self.assertEqual(im.getpixel((200, 2)), self.view.background)   # 13.3 px/cell -> margins

    def test_no_seams_at_awkward_zoom(self):
        flat = np.full((3, 32, 32, 3), (200, 40, 90), np.uint8)
        view = MosaicView(np.random.default_rng(2).integers(0, 3, (15, 15)), flat, styled=False)
        for zoom in (7.3, 13.77, 33.1):
            im, _ = view.render(7.21, 7.63, zoom, 160, 120)
            px = np.asarray(im).reshape(-1, 3)
            inside = (px != view.background).any(axis=1)
            self.assertTrue(np.all(px[inside] == (200, 40, 90)), zoom)

    def test_one_to_one_matches_the_tiles(self):
        view = MosaicView(self.choice, noisy_tiles(), styled=False)
        im, info = view.render(10.5, 8.5, 64, 320, 192)   # full size: cells 8..13 x 7..10
        self.assertEqual((info["level"], info["mix"]), (64, 0.0))
        want = view.plain[64][self.choice[7:10, 8:13]].transpose(0, 2, 1, 3, 4).reshape(192, 320, 3)
        np.testing.assert_allclose(np.asarray(im, int), want.astype(int), atol=1)

    def test_close_up_draws_few_tiles(self):
        _, info = self.view.render(10.5, 10.5, 200, 400, 300)
        self.assertLessEqual(info["tiles"], 9)

    def test_no_pop_at_a_change_of_copy_size(self):
        # Noise tiles are the harshest case: compare the step across a switch
        # of copy size with ordinary steps on either side of it.
        def frame(zoom):
            im, info = self.view.render(12.3, 9.1, zoom, 320, 240)
            return np.asarray(im, float), info["level"]
        (a, la), (b, lb), (c, lc), (d, ld) = (frame(z) for z in (31.94, 31.98, 32.02, 32.06))
        self.assertEqual((lb, lc), (32, 64))
        step = lambda x, y: np.abs(x - y).mean()
        self.assertLess(step(b, c), 1.3 * max(step(a, b), step(c, d)))


if __name__ == "__main__":
    unittest.main()
