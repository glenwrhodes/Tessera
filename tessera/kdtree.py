"""A k-d tree for colour points (NumPy only).

The tree splits the points in half again and again, each time across the
colour axis (R, G or B) where they're most spread out, until each leaf holds
at most `leaf_size` points. Every node remembers the box that its points
fit in, so a search can skip any box that is further away than the k-th
best match found so far.

Results are exact and ordered like k_nearest_brute: closest first, equal
distances by lower tile index.
"""

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class SearchTrace:
    """Every stage of query() for one cell, for drawing it."""
    cell: np.ndarray        # the colour searched for
    k: int
    path: list              # root down to the smallest node holding >= k points
    seed: int               # the node the starting radius comes from
    radius: float           # distance to the k-th closest point in the seed
    levels: list            # per tree level: [(node, inside_radius), ...]
    leaves: list            # leaves that survived, in visiting order
    ids: np.ndarray         # the k closest, closest first (same as query())
    dists: np.ndarray
    seed_measured: int      # distances measured to set the radius
    leaf_measured: int      # distances measured in the surviving leaves

    @property
    def measured(self):
        return self.seed_measured + self.leaf_measured


def smallest_k(d2, ids, k):
    """Per row, the k smallest d2 values and their ids, smallest first;
    equal values are ordered by lower id. Rows may be padded with inf, but
    each row needs at least k finite values. Returns (ids, d2), each n x k."""
    n, width = d2.shape
    if k < width:
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
    else:
        part = np.broadcast_to(np.arange(width), (n, width))
    pd = np.take_along_axis(d2, part, axis=1)
    pi = np.take_along_axis(ids, part, axis=1)
    if k < width:
        # argpartition picks arbitrarily among values tied at the cut-off;
        # redo those (rare) rows so the lower id wins.
        kth = pd.max(axis=1)
        for row in np.flatnonzero((d2 <= kth[:, None]).sum(axis=1) > k):
            cand = np.flatnonzero(d2[row] <= kth[row])
            best = cand[np.lexsort((ids[row, cand], d2[row, cand]))][:k]
            pd[row], pi[row] = d2[row, best], ids[row, best]
    order = np.lexsort((pi, pd), axis=-1)
    return np.take_along_axis(pi, order, axis=1), np.take_along_axis(pd, order, axis=1)


class KDTree:
    def __init__(self, points, leaf_size=16, seed_up=1):
        """leaf_size: most points per leaf. seed_up: how many levels above the
        smallest node holding k points to take each cell's starting radius from
        (a bigger node costs more to measure but gives a tighter radius)."""
        pts = np.asarray(points, np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            raise ValueError("need a non-empty N x D array of points")
        self.points = pts
        self.leaf_size = max(1, int(leaf_size))
        self.seed_up = max(0, int(seed_up))
        order = np.arange(len(pts))
        lo, hi, left, right, start, end, dim, split = [], [], [], [], [], [], [], []

        def build(s, e):
            node = len(start)
            box = pts[order[s:e]]
            lo.append(box.min(axis=0))
            hi.append(box.max(axis=0))
            start.append(s)
            end.append(e)
            left.append(-1)
            right.append(-1)
            dim.append(0)
            split.append(0.0)
            if e - s > self.leaf_size:
                d = int(np.argmax(hi[node] - lo[node]))
                mid = (s + e) // 2
                idx = order[s:e]
                order[s:e] = idx[np.argpartition(pts[idx, d], mid - s)]
                dim[node], split[node] = d, float(pts[order[mid], d])
                left[node] = build(s, mid)
                right[node] = build(mid, e)
            return node

        build(0, len(pts))
        self.order = order                      # leaf ranges index into this
        self.sorted_points = pts[order]         # points in tree order
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.left, self.right = np.array(left), np.array(right)
        self.start, self.end = np.array(start), np.array(end)
        self.dim, self.split = np.array(dim), np.array(split)
        self.parent = np.zeros(self.node_count, np.intp)
        inner = np.flatnonzero(self.left >= 0)
        self.parent[self.left[inner]] = inner
        self.parent[self.right[inner]] = inner

    def __len__(self):
        return len(self.points)

    @property
    def node_count(self):
        return len(self.start)

    def _box_d2(self, node, q):
        gap = np.maximum(self.lo[node] - q, 0) + np.maximum(q - self.hi[node], 0)
        return float((gap ** 2).sum())

    def query(self, cells, k, chunk=4096):
        """The k nearest points to every cell, closest first: (indices, distances),
        each ... x k. Searches all cells together, one tree level at a time."""
        cells = np.asarray(cells, np.float64)
        lead, flat = cells.shape[:-1], cells.reshape(-1, cells.shape[-1])
        k = max(1, min(k, len(self)))
        idx = np.empty((len(flat), k), np.intp)
        dist = np.empty((len(flat), k))
        for s in range(0, len(flat), chunk):
            idx[s:s + chunk], dist[s:s + chunk] = self._query_block(flat[s:s + chunk], k)
        return idx.reshape(*lead, k), dist.reshape(*lead, k)

    def _gather_d2(self, q, nodes):
        """Squared distances from each q[i] to every point under nodes[i],
        padded with inf. Returns (d2, point index), both len(q) x widest node."""
        width = int((self.end[nodes] - self.start[nodes]).max())
        slots = self.start[nodes][:, None] + np.arange(width)
        valid = slots < self.end[nodes][:, None]
        slots = np.minimum(slots, len(self) - 1)
        d2 = ((q[:, None, :] - self.sorted_points[slots]) ** 2).sum(axis=2)
        d2[~valid] = np.inf
        return d2, self.order[slots]

    def _query_block(self, q, k):
        n_q = len(q)
        rows = np.arange(n_q)
        size = self.end - self.start

        # 1. Walk every cell down to the smallest node on its path that still
        #    holds >= k points; its k-th nearest point gives a radius that is
        #    sure to contain the true k nearest.
        node = np.zeros(n_q, np.intp)
        while True:
            inner = self.left[node] >= 0
            go_left = q[rows, self.dim[node]] < self.split[node]
            child = np.where(go_left, self.left[node], self.right[node])
            move = inner & (size[np.where(inner, child, 0)] >= k)
            if not move.any():
                break
            node = np.where(move, child, node)
        for _ in range(self.seed_up):
            node = self.parent[node]                   # the root is its own parent
        d2, _ = self._gather_d2(q, node)
        radius2 = np.partition(d2, k - 1, axis=1)[:, k - 1]

        # 2. From the root, keep (cell, node) pairs whose box is within the
        #    cell's radius, one level at a time; collect the leaves reached.
        pair_q, pair_n = rows, np.zeros(n_q, np.intp)
        leaf_q, leaf_n = [], []
        while len(pair_q):
            p = q[pair_q]
            gap = np.maximum(self.lo[pair_n] - p, 0) + np.maximum(p - self.hi[pair_n], 0)
            near = (gap ** 2).sum(axis=1) <= radius2[pair_q]
            pair_q, pair_n = pair_q[near], pair_n[near]
            is_leaf = self.left[pair_n] < 0
            leaf_q.append(pair_q[is_leaf])
            leaf_n.append(pair_n[is_leaf])
            pair_q, pair_n = pair_q[~is_leaf], pair_n[~is_leaf]
            pair_q = np.concatenate([pair_q, pair_q])
            pair_n = np.concatenate([self.left[pair_n], self.right[pair_n]])
        leaf_q, leaf_n = np.concatenate(leaf_q), np.concatenate(leaf_n)

        # 3. Measure every point in those leaves and keep the ones inside the
        #    radius. Lay each cell's survivors out in its own row (padded
        #    with inf) and pick the k smallest per row.
        d2, pid = self._gather_d2(q[leaf_q], leaf_n)
        keep = d2 <= radius2[leaf_q][:, None]
        cq = np.broadcast_to(leaf_q[:, None], d2.shape)[keep]
        cq = cq.astype(np.uint16 if n_q <= 65536 else np.intp)
        cd, cp = d2[keep], pid[keep]
        by_cell = np.argsort(cq, kind="stable")          # integer radix sort: cheap
        cq, cd, cp = cq[by_cell], cd[by_cell], cp[by_cell]
        counts = np.bincount(cq, minlength=n_q)
        slot = np.arange(len(cq)) - (np.cumsum(counts) - counts)[cq]
        rows_d2 = np.full((n_q, counts.max()), np.inf)
        rows_id = np.full((n_q, counts.max()), len(self), np.intp)
        rows_d2[cq, slot], rows_id[cq, slot] = cd, cp
        ids, best = smallest_k(rows_d2, rows_id, k)
        return ids, np.sqrt(best)

    def trace(self, cell, k):
        """Run query()'s three stages for one cell and record each of them."""
        q = np.asarray(cell, np.float64).reshape(-1)
        k = max(1, min(k, len(self)))
        size = self.end - self.start

        path = [0]                                    # stage 1: walk down
        while self.left[path[-1]] >= 0:
            node = path[-1]
            child = self.left[node] if q[self.dim[node]] < self.split[node] else self.right[node]
            if size[child] < k:
                break
            path.append(int(child))
        seed = path[-1]
        for _ in range(self.seed_up):
            seed = int(self.parent[seed])
        s, e = self.start[seed], self.end[seed]
        seed_d2 = ((q - self.sorted_points[s:e]) ** 2).sum(axis=1)
        radius2 = np.partition(seed_d2, k - 1)[k - 1]

        levels, leaves, frontier = [], [], [0]        # stage 2: rule out boxes
        while frontier:
            level, below = [], []
            for node in frontier:
                inside = self._box_d2(node, q) <= radius2
                level.append((node, bool(inside)))
                if inside and self.left[node] < 0:
                    leaves.append(node)
                elif inside:
                    below += [int(self.left[node]), int(self.right[node])]
            levels.append(level)
            frontier = below

        slots = np.concatenate([np.arange(self.start[n], self.end[n]) for n in leaves])
        d2 = ((q - self.sorted_points[slots]) ** 2).sum(axis=1)   # stage 3: measure
        ids, best = smallest_k(d2[None, :], self.order[slots][None, :], k)
        return SearchTrace(q, k, path, seed, float(np.sqrt(radius2)), levels, leaves,
                           ids[0], np.sqrt(best[0]), int(e - s), int(len(slots)))

    def query_simple(self, cells, k):
        """Search one cell at a time (the textbook way). Same results as query()."""
        cells = np.asarray(cells, np.float64)
        lead, flat = cells.shape[:-1], cells.reshape(-1, cells.shape[-1])
        k = max(1, min(k, len(self)))
        idx = np.empty((len(flat), k), np.intp)
        dist = np.empty((len(flat), k))
        for row, q in enumerate(flat):
            heap = []                            # worst match on top: (-d2, -index)
            stack = [0]
            while stack:
                node = stack.pop()
                if len(heap) == k and self._box_d2(node, q) > -heap[0][0]:
                    continue
                if self.left[node] < 0:          # leaf: measure its points
                    s, e = self.start[node], self.end[node]
                    d2s = ((self.sorted_points[s:e] - q) ** 2).sum(axis=1)
                    for d2, i in zip(d2s.tolist(), self.order[s:e].tolist()):
                        item = (-d2, -i)
                        if len(heap) < k:
                            heapq.heappush(heap, item)
                        elif item > heap[0]:
                            heapq.heapreplace(heap, item)
                else:                            # visit the near side first
                    near, far = self.left[node], self.right[node]
                    if q[self.dim[node]] >= self.split[node]:
                        near, far = far, near
                    stack.append(far)
                    stack.append(near)
            best = sorted((-d, -i) for d, i in heap)
            idx[row] = [i for _, i in best]
            dist[row] = np.sqrt([d for d, _ in best])
        return idx.reshape(*lead, k), dist.reshape(*lead, k)
