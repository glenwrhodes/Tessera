import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tessera.frames import (H, PLOT, W, SearchScene, font, ordinal, pick_cells, wrap,
                            write_frames)
from tessera.grid import cell_averages
from tessera.tiles import tileset_from_images


def small_scene():
    rng = np.random.default_rng(0)
    tiles = tileset_from_images([Image.new("RGB", (8, 8), tuple(int(v) for v in c))
                                 for c in rng.uniform(0, 255, (300, 3))],
                                [f"t{i}" for i in range(300)], size=8)
    pic = Image.fromarray(rng.integers(0, 255, (60, 90, 3), dtype=np.uint8))
    colors = cell_averages(np.asarray(pic), 10)
    return SearchScene(pic, colors, 10, tiles, pick_cells(colors), k=16)


class FrameTests(unittest.TestCase):
    def test_ordinal(self):
        self.assertEqual([ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 32)],
                         ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "32nd"])

    def test_pick_cells_finds_the_eye(self):
        colors = np.full((9, 9, 3), 120.0)
        colors[2:5, 5:8] = 245.0              # a white face patch
        colors[3, 6] = 20.0                   # with a dark pupil in it
        colors[7, 0:3] = 10.0                 # and a dark patch elsewhere
        labels = dict(pick_cells(colors))
        self.assertEqual(labels["the eye"], (3, 6))

    def test_every_caption_fits_on_screen(self):
        scene = small_scene()
        draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        captions = {s["caption"] for s in scene.states()}
        self.assertGreater(len(captions), 10)
        for caption in captions:
            self.assertLessEqual(len(wrap(draw, caption, font(20), PLOT)), 3, caption)

    def test_write_frames_numbers_dedupes_and_clears_old(self):
        frames = [Image.new("RGB", (4, 4), c) for c in ("red", "red", "blue")]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "frame_09999.png").write_bytes(b"old")
            Path(d, "keep.txt").write_text("not ours")
            n = write_frames(frames, lambda im: im, d)
            names = sorted(p.name for p in Path(d).iterdir())
            self.assertEqual(n, 3)
            self.assertEqual(names, ["frame_00000.png", "frame_00001.png", "frame_00002.png", "keep.txt"])
            self.assertEqual(Path(d, "frame_00000.png").read_bytes(), Path(d, "frame_00001.png").read_bytes())
            self.assertEqual(Image.open(Path(d, "frame_00002.png")).getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(write_frames(frames, lambda im: im, d, limit=1), 1)

    def test_scene_renders_full_size_frames(self):
        scene = small_scene()
        states = list(scene.states())
        for j in (0, len(states) // 3, -1):
            self.assertEqual(scene.render(states[j]).size, (W, H))
        self.assertEqual(states[-1]["checks"][0] + states[-1]["checks"][1],
                         scene.tree.trace(scene.cell_colors[scene.cells[-1][1]], 16).measured)


if __name__ == "__main__":
    unittest.main()
