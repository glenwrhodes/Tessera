import unittest

import numpy as np

from tessera.tiles import TileSet
from tessera.viewer import CLICK_SLOP, SETTLE, ViewerController
from tessera.viewport import MosaicView


def make_controller(width=400, height=300):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (10, 32, 32, 3), dtype=np.uint8)
    tiles = TileSet([f"t{i}.jpg" for i in range(10)], images,
                    images.reshape(10, -1, 3).mean(axis=1))
    choice = rng.integers(0, 10, (40, 60))
    cells = rng.uniform(0, 255, (40, 60, 3))
    return ViewerController(MosaicView(choice, images), tiles, cells, width, height)


class ZoomAndPanTests(unittest.TestCase):
    def test_point_under_cursor_stays_put_while_zooming(self):
        ctl = make_controller()
        for x, y, steps in [(50, 40, 3), (390, 290, 2.5), (200, 150, -1), (10, 280, 7), (300, 20, -20)]:
            before = ctl.to_world(x, y)
            ctl.scroll(x, y, steps, now=0)
            np.testing.assert_allclose(ctl.to_world(x, y), before, atol=1e-9)

    def test_zoom_is_limited(self):
        ctl = make_controller()
        ctl.scroll(200, 150, 100, now=0)
        self.assertEqual(ctl.zoom, ctl.zoom_limits[1])
        ctl.scroll(200, 150, -100, now=0)
        self.assertEqual(ctl.zoom, ctl.zoom_limits[0])

    def test_drag_moves_the_picture_with_the_mouse(self):
        ctl = make_controller()
        ctl.scroll(200, 150, 4, now=0)
        grabbed = ctl.to_world(100, 100)
        ctl.press(100, 100, now=1)
        ctl.drag(130, 80, now=1.1)
        self.assertEqual(ctl.release(160, 60, now=1.2), "drag")
        np.testing.assert_allclose(ctl.to_world(160, 60), grabbed, atol=1e-9)
        self.assertIsNone(ctl.selected)

    def test_pan_stays_on_the_picture(self):
        ctl = make_controller()
        ctl.press(200, 150, 0)
        ctl.release(200 + 5000, 150 + 5000, 0.1)
        self.assertTrue(0 <= ctl.cx <= 60 and 0 <= ctl.cy <= 40)


class ClickAndKeyTests(unittest.TestCase):
    def test_click_opens_a_card_with_the_right_numbers(self):
        ctl = make_controller()
        ctl.scroll(200, 150, 6, now=0)
        ctl.press(210, 160, now=1)
        self.assertEqual(ctl.release(210 + CLICK_SLOP - 1, 160, now=1.1), "click")
        r, c = ctl.selected
        self.assertEqual((r, c), ctl.cell_at(210 + CLICK_SLOP - 1, 160))
        card = ctl.card_info(r, c)
        tile = ctl.view.choice[r, c]
        self.assertEqual(card["name"], f"t{tile}.jpg")
        want = np.sqrt(((ctl.tiles.colors[tile] - ctl.cell_colors[r, c]) ** 2).sum())
        self.assertAlmostEqual(card["distance"], want)

    def test_clicking_off_the_picture_closes_the_card(self):
        ctl = make_controller()
        ctl.press(200, 150, 0)
        ctl.release(200, 150, 0)
        self.assertIsNotNone(ctl.selected)
        ctl.press(2, 2, 1)                    # margin outside the mosaic
        ctl.release(2, 2, 1)
        self.assertIsNone(ctl.selected)

    def test_double_click_zero_and_escape(self):
        ctl = make_controller()
        home = (ctl.cx, ctl.cy, ctl.zoom)
        ctl.scroll(50, 50, 5, now=0)
        ctl.press(200, 150, 0)
        ctl.release(200, 150, 0)
        ctl.key("Escape", 1)
        self.assertIsNone(ctl.selected)
        ctl.double_click(10, 10, 2)
        self.assertEqual((ctl.cx, ctl.cy, ctl.zoom), home)
        ctl.scroll(50, 50, 5, now=3)
        ctl.key("0", 4)
        self.assertEqual((ctl.cx, ctl.cy, ctl.zoom), home)


class DrawingTests(unittest.TestCase):
    def test_quick_while_moving_then_sharp_then_cached(self):
        ctl = make_controller()
        ctl.scroll(200, 150, 2, now=10.0)
        img, info = ctl.render(10.05)
        self.assertTrue(info["quick"])
        self.assertEqual(img.size, (400, 300))
        img2, info2 = ctl.render(10.0 + SETTLE + 0.01)
        self.assertFalse(info2["quick"])
        self.assertEqual(img2.size, (400, 300))
        img3, info3 = ctl.render(20.0)
        self.assertTrue(info3["cached"])
        self.assertIs(img3, img2)

    def test_card_is_drawn(self):
        ctl = make_controller(800, 500)
        plain, _ = ctl.render(99)
        ctl.press(400, 250, 100)
        ctl.release(400, 250, 100)
        with_card, _ = ctl.render(101)
        self.assertNotEqual(plain.tobytes(), with_card.tobytes())


if __name__ == "__main__":
    unittest.main()
