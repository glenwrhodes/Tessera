"""Match cells to tiles and assemble the mosaic."""

import numpy as np


def match_brute(cell_colors, tile_colors, chunk=4096):
    """For every cell colour, the index of the tile whose average colour is
    closest (straight-line distance in RGB). Compares each cell with every tile.

    cell_colors: ... x 3 (any leading shape, e.g. rows x cols x 3)
    tile_colors: M x 3
    Returns an int array with the leading shape of cell_colors.
    Ties go to the lower tile index.
    """
    tile_colors = np.asarray(tile_colors, np.float64)
    if len(tile_colors) == 0:
        raise ValueError("no tiles to match against")
    cells = np.asarray(cell_colors, np.float64)
    flat = cells.reshape(-1, 3)
    out = np.empty(len(flat), np.intp)
    for start in range(0, len(flat), chunk):
        block = flat[start:start + chunk]
        d2 = ((block[:, None, :] - tile_colors[None, :, :]) ** 2).sum(axis=2)
        out[start:start + chunk] = d2.argmin(axis=1)
    return out.reshape(cells.shape[:-1])


def assemble(tile_images, choice):
    """Paste tile_images[choice[r, c]] at grid position (r, c).

    tile_images: M x S x S x 3 uint8
    choice:      rows x cols tile indices
    Returns rows*S x cols*S x 3 uint8 pixels.
    """
    rows, cols = choice.shape
    s = tile_images.shape[1]
    grid = tile_images[choice]                       # rows x cols x S x S x 3
    return grid.transpose(0, 2, 1, 3, 4).reshape(rows * s, cols * s, 3)
