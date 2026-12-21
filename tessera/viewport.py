"""Draw any window of a huge mosaic without ever building the whole picture.

The mosaic lives in "cell" units: the photo chosen for grid cell (row, col)
covers x in [col, col+1), y in [row, row+1). A view is a centre (cx, cy) in
cells and a zoom in screen pixels per cell.

Each tile is kept at several sizes (160, 80, 40, ... px), all shrunk from the
full photo. A frame assembles only the visible cells from the smallest copy
that is at least as big as a tile on screen, then resizes that block once to
the exact window. One resize per frame means no seams between tiles, and
because every copy comes from the same photo, switching copy sizes doesn't pop.

Grout and bevel are put on the full-size photos before shrinking, so they
keep their proportions at every size, and they fade out as tiles get small,
so they never show as a grid over the picture.
"""

import math

import numpy as np
from PIL import Image

from .look import style_tiles

GROUT_FADE = (12.0, 48.0)     # grout invisible below 12 px per tile, full from 48 px
SWITCH_FADE = 0.8             # crossfade to the next copy over the last 20% before it


def smoothstep(lo, hi, x):
    t = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return t * t * (3 - 2 * t)


def shrink_all(images, size):
    """N x S x S x 3 uint8 -> N x size x size x 3, each shrunk with Lanczos."""
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.Resampling.LANCZOS))
                     for im in images])


class MosaicView:
    def __init__(self, choice, tile_images, styled=True, smallest=5, background=(18, 18, 22)):
        """choice: rows x cols tile indices. tile_images: N x S x S x 3 full photos."""
        self.choice = np.asarray(choice)
        self.rows, self.cols = self.choice.shape
        self.full = tile_images.shape[1]
        self.background = background
        sizes = [self.full]
        while sizes[-1] // 2 >= smallest:
            sizes.append(sizes[-1] // 2)
        self.sizes = sizes                                       # biggest first
        self.plain = {self.full: tile_images}
        self.styled = None
        if styled:     # in chunks, to keep the float working copy small
            self.styled = {self.full: np.concatenate(
                [style_tiles(tile_images[i:i + 64]) for i in range(0, len(tile_images), 64)])}
        for s in sizes[1:]:
            self.plain[s] = shrink_all(tile_images, s)
            if styled:
                self.styled[s] = shrink_all(self.styled[self.full], s)

    @property
    def full_size(self):
        """Pixel size of the whole mosaic at full photo resolution (never built)."""
        return self.cols * self.full, self.rows * self.full

    def fit_zoom(self, width, height):
        return min(width / self.cols, height / self.rows)

    def level_for(self, zoom):
        """Smallest stored tile size >= zoom (the biggest one past that)."""
        fitting = [s for s in self.sizes if s >= zoom]
        return min(fitting) if fitting else self.full

    def grout_alpha(self, zoom):
        return smoothstep(*GROUT_FADE, zoom) if self.styled is not None else 0.0

    def render(self, cx, cy, zoom, width, height, resample=Image.Resampling.LANCZOS,
               crossfade=True):
        """Draw the window centred on (cx, cy) cells at `zoom` px per cell.
        A cheaper filter and crossfade=False make a quicker, slightly rougher
        frame. Returns (PIL image, info dict)."""
        out = Image.new("RGB", (width, height), self.background)
        half_w, half_h = width / 2 / zoom, height / 2 / zoom
        wx0, wx1, wy0, wy1 = cx - half_w, cx + half_w, cy - half_h, cy + half_h
        vx0, vx1 = max(wx0, 0.0), min(wx1, float(self.cols))   # visible part of the mosaic
        vy0, vy1 = max(wy0, 0.0), min(wy1, float(self.rows))
        level = self.level_for(zoom)
        alpha = self.grout_alpha(zoom)
        info = dict(zoom=zoom, level=level, tiles=0, grout=alpha)
        if vx0 >= vx1 or vy0 >= vy1:
            return out, info

        c0, c1 = int(math.floor(vx0)), min(self.cols, int(math.ceil(vx1)))
        r0, r1 = int(math.floor(vy0)), min(self.rows, int(math.ceil(vy1)))
        cells = self.choice[r0:r1, c0:c1]
        info["tiles"] = cells.size

        # Where the visible part of the mosaic lands on screen.
        sx0, sy0 = (vx0 - wx0) * zoom, (vy0 - wy0) * zoom
        sx1, sy1 = (vx1 - wx0) * zoom, (vy1 - wy0) * zoom
        px0, py0 = round(sx0), round(sy0)
        size = (max(1, round(sx1) - px0), max(1, round(sy1) - py0))

        def resized(images, lv):
            block = self._assemble(images[lv], cells)
            box = ((vx0 - c0) * lv, (vy0 - r0) * lv, (vx1 - c0) * lv, (vy1 - r0) * lv)
            return Image.fromarray(block).resize(size, resample, box=box)

        def draw(lv):
            # Resizing is linear, so blending after the resize (on the small,
            # screen-sized images) gives the same picture much faster.
            if alpha <= 0:
                return resized(self.plain, lv)
            if alpha >= 1:
                return resized(self.styled, lv)
            return Image.blend(resized(self.plain, lv), resized(self.styled, lv), alpha)

        part = draw(level)
        # Just below a switch to the next bigger copy, fade towards it, so the
        # switch itself is invisible.
        mix = smoothstep(SWITCH_FADE, 1.0, zoom / level) if level < self.full and crossfade else 0.0
        if mix > 0:
            bigger = self.sizes[self.sizes.index(level) - 1]
            part = Image.blend(part, draw(bigger), mix)
        info["mix"] = mix
        out.paste(part, (px0, py0))
        return out, info

    @staticmethod
    def _assemble(images, cells):
        rows, cols = cells.shape
        s = images.shape[1]
        return images[cells].transpose(0, 2, 1, 3, 4).reshape(rows * s, cols * s, 3)
