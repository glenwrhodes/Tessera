import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tessera.tiles import (color_family, color_order, contact_sheet, family_counts,
                           load_tiles, rgb_to_hsv, square_crop, tileset_from_images)


class TileTests(unittest.TestCase):
    def test_square_crop_keeps_the_centre(self):
        im = Image.new("RGB", (30, 10), (0, 0, 0))
        im.paste((255, 255, 255), (10, 0, 20, 10))
        sq = square_crop(im)
        self.assertEqual(sq.size, (10, 10))
        self.assertEqual(sq.getpixel((0, 0)), (255, 255, 255))

    def test_average_colour_and_thumbnail(self):
        im = Image.new("RGB", (20, 20), (0, 0, 0))
        im.paste((200, 100, 50), (0, 0, 10, 20))     # left half coloured
        tiles = tileset_from_images([im], ["a"], size=8)
        np.testing.assert_allclose(tiles.colors[0], [100, 50, 25])
        self.assertEqual(tiles.images.shape, (1, 8, 8, 3))

    def test_load_folder_keeps_names_and_colours_together(self):
        with tempfile.TemporaryDirectory() as d:
            Image.new("RGB", (32, 24), (255, 0, 0)).save(Path(d, "b_red.png"))
            Image.new("RGB", (16, 16), (0, 0, 255)).save(Path(d, "a_blue.png"))
            Path(d, "notes.txt").write_text("not a picture")
            Path(d, "broken.jpg").write_bytes(b"not really a jpeg")
            tiles = load_tiles(d, size=8)
        self.assertEqual(tiles.names, ["a_blue.png", "b_red.png"])
        np.testing.assert_allclose(tiles.colors, [[0, 0, 255], [255, 0, 0]])
        self.assertEqual(tiles.size, 8)

    def test_empty_folder_gives_empty_tileset(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(load_tiles(d)), 0)

    def test_rgb_to_hsv(self):
        hsv = rgb_to_hsv([[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]])
        np.testing.assert_allclose(hsv[:, 0], [0, 1 / 3, 2 / 3, 0])
        np.testing.assert_allclose(hsv[:, 1], [1, 1, 1, 0])

    def test_colour_order_runs_hues_then_greys(self):
        colors = np.array([[200, 200, 200], [0, 0, 255], [30, 30, 30],
                           [255, 0, 10], [0, 200, 0], [255, 220, 0]], float)
        order = list(color_order(colors))
        self.assertEqual(order, [3, 5, 4, 1, 2, 0])   # red, yellow, green, blue, dark, light

    def test_colour_families(self):
        self.assertEqual(color_family((220, 20, 30)), "red")
        self.assertEqual(color_family((240, 200, 20)), "yellow")
        self.assertEqual(color_family((20, 60, 200)), "blue")
        self.assertEqual(color_family((10, 10, 12)), "black")
        self.assertEqual(color_family((245, 245, 240)), "white")
        counts = family_counts([(220, 20, 30), (230, 10, 10)])
        self.assertEqual(counts["red"], 2)
        self.assertEqual(counts["blue"], 0)

    def test_contact_sheet_size(self):
        tiles = tileset_from_images([Image.new("RGB", (5, 5))] * 5, list("abcde"), size=10)
        sheet = contact_sheet(tiles, cols=4, thumb=10, gap=2)
        self.assertEqual(sheet.size, (4 * 12 + 2, 2 * (10 + 4 + 2) + 2))


if __name__ == "__main__":
    unittest.main()
