"""Tile indexing: read a folder of pictures, keep each tile with its average colour."""

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


@dataclass
class TileSet:
    """Tiles and their colours, kept in the same order.

    names:  N file names
    images: N x size x size x 3 uint8 thumbnails
    colors: N x 3 float average RGB (worked out from the full-size picture)
    """
    names: list
    images: np.ndarray
    colors: np.ndarray

    def __len__(self):
        return len(self.names)

    @property
    def size(self):
        return self.images.shape[1]


def square_crop(image):
    """Centre-crop a PIL image to a square."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def average_color(pixels):
    """Mean RGB of an H x W x 3 array."""
    return pixels[..., :3].reshape(-1, 3).astype(np.float64).mean(axis=0)


def tileset_from_images(images, names, size):
    """Build a TileSet from PIL images (any size or shape)."""
    thumbs, colors = [], []
    for image in images:
        square = square_crop(image.convert("RGB"))
        colors.append(average_color(np.asarray(square)))
        thumbs.append(np.asarray(square.resize((size, size), Image.Resampling.LANCZOS)))
    if not thumbs:
        return TileSet([], np.zeros((0, size, size, 3), np.uint8), np.zeros((0, 3)))
    return TileSet(list(names), np.stack(thumbs), np.array(colors))


def load_tiles(folder, size=48):
    """Read every picture in `folder` (sorted by name). Unreadable files are skipped."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"tile folder not found: {folder}")
    images, names = [], []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            with Image.open(path) as im:
                im.load()
                images.append(im.convert("RGB"))
            names.append(path.name)
        except OSError as err:
            print(f"skipping {path.name}: {err}", file=sys.stderr)
    return tileset_from_images(images, names, size)


def rgb_to_hsv(colors):
    """N x 3 RGB (0-255) -> N x 3 HSV, each in 0..1."""
    c = np.asarray(colors, np.float64).reshape(-1, 3) / 255.0
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx, mn = c.max(axis=1), c.min(axis=1)
    d = mx - mn
    safe = np.where(d > 0, d, 1.0)
    h = np.where(mx == r, ((g - b) / safe) % 6,
        np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6.0
    h = np.where(d > 0, h, 0.0)
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1.0), 0.0)
    return np.stack([h, s, mx], axis=1)


NEUTRAL_SATURATION = 0.2
DARK_VALUE = 0.2


def color_order(colors):
    """Indices that run through the colours: hues first (red round to pink),
    then the near-greys from dark to light."""
    hsv = rgb_to_hsv(colors)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    neutral = (s < NEUTRAL_SATURATION) | (v < DARK_VALUE)
    hue = (h + 1 / 24) % 1.0           # so deep reds just below 360° sort with reds
    hue_key = np.where(neutral, 0.0, np.floor(hue * 24))
    # lexsort sorts by the last key first.
    return np.lexsort((v, hue_key, neutral))


# Hue families in degrees (start, end, name). Red wraps around 0.
HUE_FAMILIES = [(15, 45, "orange"), (45, 70, "yellow"), (70, 160, "green"),
                (160, 200, "cyan"), (200, 260, "blue"), (260, 300, "purple"),
                (300, 345, "pink")]


def color_family(rgb):
    """Plain-English colour family for one RGB colour."""
    h, s, v = rgb_to_hsv([rgb])[0]
    if v < DARK_VALUE:
        return "black"
    if s < NEUTRAL_SATURATION:
        return "white" if v > 0.8 else "grey"
    deg = h * 360
    for start, end, name in HUE_FAMILIES:
        if start <= deg < end:
            return name
    return "red"


FAMILY_ORDER = ["red", "orange", "yellow", "green", "cyan", "blue", "purple",
                "pink", "black", "grey", "white"]


def family_counts(colors):
    """Counter of colour families, with every family present (zeros included)."""
    counts = Counter({name: 0 for name in FAMILY_ORDER})
    counts.update(color_family(c) for c in colors)
    return counts


def contact_sheet(tiles, order=None, cols=32, thumb=48, gap=4):
    """A PIL image laying out tiles in `order`, each with its average colour
    as a swatch underneath."""
    order = color_order(tiles.colors) if order is None else order
    swatch = max(4, thumb // 3)
    cell_w, cell_h = thumb + gap, thumb + swatch + gap
    rows = max(1, -(-len(order) // cols))
    sheet = Image.new("RGB", (cols * cell_w + gap, rows * cell_h + gap), (24, 24, 24))
    for slot, i in enumerate(order):
        x = gap + (slot % cols) * cell_w
        y = gap + (slot // cols) * cell_h
        photo = Image.fromarray(tiles.images[i])
        if photo.width != thumb:
            photo = photo.resize((thumb, thumb), Image.Resampling.LANCZOS)
        sheet.paste(photo, (x, y))
        color = tuple(int(round(c)) for c in tiles.colors[i])
        sheet.paste(color, (x, y + thumb, x + thumb, y + thumb + swatch))
    return sheet
