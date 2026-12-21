"""Race the brute-force matcher against the k-d tree on the same cells."""

import time

import numpy as np

from .kdtree import KDTree
from .mosaic import k_nearest_brute

SLOW = 10.0          # seconds; anything slower than this is only run once


def _timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def race(cells, tile_colors, k, repeats=3, textbook=False):
    """Time brute force, the k-d tree (build + search) and optionally the
    textbook one-cell-at-a-time tree search. Runs alternate, best time kept.
    Returns a dict of seconds plus whether every method picked the same tiles."""
    contenders = {"brute": lambda: k_nearest_brute(cells, tile_colors, k)}
    tree, build_s = _timed(lambda: KDTree(tile_colors))
    contenders["tree"] = lambda: tree.query(cells, k)
    if textbook:
        contenders["textbook"] = lambda: tree.query_simple(cells, k)
    best = {name: np.inf for name in contenders}
    results = {}
    for attempt in range(repeats):
        for name, fn in contenders.items():
            if attempt > 0 and best[name] > SLOW:
                continue
            results[name], seconds = _timed(fn)
            best[name] = min(best[name], seconds)
    for _ in range(repeats - 1):
        build_s = min(build_s, _timed(lambda: KDTree(tile_colors))[1])
    ref_i, ref_d = results["brute"]
    same = all(np.array_equal(i, ref_i) and np.array_equal(d, ref_d)
               for name, (i, d) in results.items() if name != "brute")
    return {**best, "build": build_s, "same": same}
