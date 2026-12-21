"""Match cells to tiles and assemble the mosaic."""

import numpy as np

from .kdtree import smallest_k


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
    chunk = max(1, min(chunk, BRUTE_BUDGET // len(tile_colors)))
    cells = np.asarray(cell_colors, np.float64)
    flat = cells.reshape(-1, 3)
    out = np.empty(len(flat), np.intp)
    for start in range(0, len(flat), chunk):
        block = flat[start:start + chunk]
        d2 = ((block[:, None, :] - tile_colors[None, :, :]) ** 2).sum(axis=2)
        out[start:start + chunk] = d2.argmin(axis=1)
    return out.reshape(cells.shape[:-1])


BRUTE_BUDGET = 2_000_000     # cell-tile pairs per chunk, to keep memory bounded


def k_nearest_brute(cell_colors, tile_colors, k, chunk=2048):
    """The k closest tiles to every cell colour, closest first, comparing each
    cell with every tile. Returns (indices, distances), each ... x k, where
    ... is the leading shape of cell_colors. k is capped at the tile count.
    Equal distances are ordered by tile index, so the result is exact."""
    tile_colors = np.asarray(tile_colors, np.float64)
    if len(tile_colors) == 0:
        raise ValueError("no tiles to match against")
    m = len(tile_colors)
    k = max(1, min(k, m))
    chunk = max(1, min(chunk, BRUTE_BUDGET // m))
    cells = np.asarray(cell_colors, np.float64)
    flat = cells.reshape(-1, 3)
    idx = np.empty((len(flat), k), np.intp)
    dist = np.empty((len(flat), k))
    for start in range(0, len(flat), chunk):
        block = flat[start:start + chunk]
        d2 = ((block[:, None, :] - tile_colors[None, :, :]) ** 2).sum(axis=2)
        ids = np.broadcast_to(np.arange(m), d2.shape)
        best_ids, best_d2 = smallest_k(d2, ids, k)
        idx[start:start + chunk] = best_ids
        dist[start:start + chunk] = np.sqrt(best_d2)
    lead = cells.shape[:-1]
    return idx.reshape(*lead, k), dist.reshape(*lead, k)


def pick_spread(candidates, radius, dists=None, slack=None):
    """Choose one tile per cell from its candidate list (closest first), never
    reusing a tile already placed within `radius` cells (in any direction,
    diagonals included). Cells are filled row by row.

    With dists and slack: a cell may break that rule when the best tile it
    allows is more than `slack` further away in colour than the best tile
    that merely isn't touching a copy of itself; it then takes the latter.
    A tile is never placed right next to itself (diagonals included) unless
    every candidate is blocked.

    If every candidate is blocked the closest one is used anyway; the number
    of such cells is returned. With more than 2*radius*(radius+1) candidates
    per cell that can't happen, because that's how many cells inside the
    radius are already filled.

    candidates: rows x cols x k tile indices.  radius 0 = always the closest.
    dists:      rows x cols x k colour distances, same order (needed for slack).
    Returns (choice rows x cols, fallback count).
    """
    rows, cols, _ = candidates.shape
    choice = np.full((rows, cols), -1, np.intp)
    fallbacks = 0
    use_slack = slack is not None and dists is not None and radius > 1

    def first_free(cand, blocked):
        return next((j for j, t in enumerate(cand) if t not in blocked), None)

    for r in range(rows):
        for c in range(cols):
            cand = candidates[r, c].tolist()
            far = set(choice[max(0, r - radius):r + 1, max(0, c - radius):c + radius + 1].ravel().tolist())
            pick = first_free(cand, far)
            if use_slack:
                near = set(choice[max(0, r - 1):r + 1, max(0, c - 1):c + 2].ravel().tolist())
                ok = first_free(cand, near)
                if ok is not None and (pick is None or dists[r, c, pick] - dists[r, c, ok] > slack):
                    pick = ok
            if pick is None:
                choice[r, c] = cand[0]
                fallbacks += 1
            else:
                choice[r, c] = cand[pick]
    return choice, fallbacks


TREE_FROM = 600      # with search="auto", use the k-d tree from this many tiles up
                     # (measured crossover: brute wins below ~400 tiles, tree above ~800)


def choose_tiles(cell_colors, tile_colors, near=32, spread=3, slack=10, search="auto"):
    """The whole matching step: find each cell's `near` closest tiles, then
    pick one per cell with the spread rule. slack=None never breaks the rule.
    Returns (choice, fallbacks, search used)."""
    if search == "auto":
        search = "tree" if len(tile_colors) >= TREE_FROM else "brute"
    k = 1 if spread == 0 else near
    if search == "tree":
        from .kdtree import KDTree
        candidates, dists = KDTree(tile_colors).query(cell_colors, k)
    else:
        candidates, dists = k_nearest_brute(cell_colors, tile_colors, k)
    choice, fallbacks = pick_spread(candidates, spread, dists, slack)
    return choice, fallbacks, search


def near_repeats(choice, radius):
    """How many cells share their tile with another cell within `radius`."""
    rows, cols = choice.shape
    hit = np.zeros(choice.shape, bool)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            here = (slice(max(0, -dr), rows - max(0, dr)), slice(max(0, -dc), cols - max(0, dc)))
            there = (slice(max(0, dr), rows - max(0, -dr)), slice(max(0, dc), cols - max(0, -dc)))
            hit[here] |= choice[here] == choice[there]
    return int(hit.sum())


def color_error(cell_colors, tile_colors, choice):
    """Per-cell distance in RGB between each cell and its chosen tile's average."""
    diff = np.asarray(cell_colors, np.float64) - np.asarray(tile_colors, np.float64)[choice]
    return np.sqrt((diff ** 2).sum(axis=-1))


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
