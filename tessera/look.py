"""The set-tile look: a thin dark grout line and a slight bevel, lit from the
top left. Colours are never tinted: the bevel lightens the top and left
edges and darkens the bottom and right edges by matching amounts, so each
tile's average colour barely moves and the bird doesn't grey out from afar.
"""

import numpy as np

GROUT_COLOR = (34, 32, 30)


def grout_width(size):
    """Grout on each side of a tile (the line between two tiles is twice this)."""
    return max(1, round(size / 32))


def tile_alpha(size, grout, corner=None, ss=4):
    """size x size coverage of the tile face (1) versus grout (0), with
    slightly rounded corners. Supersampled `ss` times for smooth edges."""
    corner = max(1.0, size / 14) if corner is None else corner
    n = size * ss
    p = (np.arange(n) + 0.5) / ss                    # sample positions in pixels
    x, y = np.meshgrid(p, p)
    lo, hi = grout + corner, size - grout - corner   # rounded-rect inner box
    dx = np.maximum(np.maximum(lo - x, x - hi), 0)
    dy = np.maximum(np.maximum(lo - y, y - hi), 0)
    inside = (dx ** 2 + dy ** 2 <= corner ** 2)
    return inside.reshape(size, ss, size, ss).mean(axis=(1, 3))


def tile_shading(size, grout, bevel=None):
    """size x size shading in -1..1: +1 at the top/left edge of the tile face,
    -1 at the bottom/right edge, fading to 0 over `bevel` pixels."""
    bevel = max(1.0, size / 11) if bevel is None else bevel
    p = np.arange(size) + 0.5
    x, y = np.meshgrid(p, p)
    to_light = np.minimum(x, y) - grout              # distance in from top / left
    to_dark = size - grout - np.maximum(x, y)        # distance in from bottom / right
    light = np.clip(1 - to_light / bevel, 0, 1)
    dark = np.clip(1 - to_dark / bevel, 0, 1)
    return np.where(to_light < to_dark, light, np.where(to_dark < to_light, -dark, 0.0))


def style_tiles(images, strength=0.16, grout=None, bevel=None, grout_color=GROUT_COLOR):
    """Give every tile (N x S x S x 3 uint8) grout and a bevel. Returns uint8."""
    size = images.shape[1]
    grout = grout_width(size) if grout is None else grout
    shade = tile_shading(size, grout, bevel)[None, :, :, None] * strength * 255
    alpha = tile_alpha(size, grout)[None, :, :, None]
    lit = np.clip(images.astype(np.float32) + shade, 0, 255)
    out = lit * alpha + np.array(grout_color, np.float32) * (1 - alpha)
    return np.rint(out).astype(np.uint8)
