"""Cut a picture into square cells and work with each cell's average colour."""

import numpy as np


def cell_size_for(width, cols):
    """Whole-pixel cell size that gives roughly `cols` cells across `width`."""
    if cols < 1:
        raise ValueError("cols must be at least 1")
    return max(1, round(width / cols))


def cell_averages(pixels, cell):
    """Average colour of every square cell.

    pixels: H x W x 3 array. Leftover edge pixels that don't fill a whole
    cell are trimmed evenly from both sides (a centred crop).
    Returns a rows x cols x 3 float array.
    """
    h, w = pixels.shape[:2]
    rows, cols = h // cell, w // cell
    if rows == 0 or cols == 0:
        raise ValueError(f"picture {w}x{h} is smaller than one {cell}px cell")
    top = (h - rows * cell) // 2
    left = (w - cols * cell) // 2
    block = pixels[top:top + rows * cell, left:left + cols * cell, :3]
    block = block.astype(np.float64).reshape(rows, cell, cols, cell, 3)
    return block.mean(axis=(1, 3))


def cell_box(height, width, cell, row, col):
    """Pixel rectangle (x0, y0, x1, y1) of grid cell (row, col) in a picture of
    this size, using the same centred crop as cell_averages."""
    rows, cols = height // cell, width // cell
    if not (0 <= row < rows and 0 <= col < cols):
        raise IndexError(f"cell ({row}, {col}) is outside the {rows} x {cols} grid")
    top, left = (height - rows * cell) // 2, (width - cols * cell) // 2
    x0, y0 = left + col * cell, top + row * cell
    return x0, y0, x0 + cell, y0 + cell


def paint_cells(colors, cell):
    """Paint each colour as a flat cell x cell square. Returns uint8 pixels."""
    flat = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    return flat.repeat(cell, axis=0).repeat(cell, axis=1)
