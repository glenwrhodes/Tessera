"""Frame mode: scenes drawn straight to numbered PNG files. Nothing is shown
on screen and nothing is captured from it.

Scene 1 ("search") follows one cell at a time through the k-d tree search:
the photos are dots at their colour, the tree's boxes are drawn over them,
and the stages of KDTree.query() play out step by step (via KDTree.trace).
"""

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import COPYRIGHT
from .grid import cell_box
from .kdtree import KDTree
from .tiles import color_family

W, H, FPS = 1600, 900, 30
BG = (18, 18, 22)
TEXT = (236, 236, 236)
MUTED = (150, 150, 162)
NOTE = (205, 205, 215)
FAINT = (78, 78, 90)
WHITE = (255, 255, 255)
SEED = (80, 200, 255)
KEEP = (90, 225, 120)
OUT = (58, 58, 64)
HIDDEN = (80, 110, 230)
WIN = (255, 210, 60)

PLOT_X, PLOT_Y, PLOT = 850, 100, 700      # the colour plot (a square)
PIC_X, PIC_Y, PIC_W = 30, 88, 700         # the picture
CHANNELS = ("red", "green", "blue")

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.load_default(size=size)
    return _fonts[size]


def wrap(draw, text, fnt, width):
    """Split text into lines that fit `width` pixels."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def seconds(s):
    return max(1, round(s * FPS))


def ordinal(n):
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def ease(t):
    return t * t * (3 - 2 * t)


def pick_cells(cell_colors):
    """Four cells worth watching: a red, a yellow, a dark green and an 'eye'
    (the dark cell whose neighbours are brightest). Returns [(label, (r, c))]."""
    def nearest(target):
        d = ((cell_colors - np.array(target, float)) ** 2).sum(axis=-1)
        return tuple(int(v) for v in np.unravel_index(d.argmin(), d.shape))
    lum = cell_colors @ np.array([0.299, 0.587, 0.114])
    pad = np.pad(lum, 1, mode="edge")
    h, w = lum.shape
    around = sum(pad[1 + dr:h + 1 + dr, 1 + dc:w + 1 + dc]
                 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)) / 8
    eye = tuple(int(v) for v in np.unravel_index((around - lum).argmax(), lum.shape))
    return [("a red feather", nearest((205, 30, 30))), ("a yellow feather", nearest((235, 190, 20))),
            ("background leaves", nearest((45, 70, 40))), ("the eye", eye)]


class SearchScene:
    """Scene 1: how the k-d tree finds a tile for a cell.

    picture:     the PIL picture the mosaic is made from
    cell_colors: rows x cols x 3 average colours of its grid
    cell:        grid cell size in picture pixels
    tiles:       TileSet (thumbnails at any size)
    cells:       [(label, (row, col)), ...] to search for, in order
    """

    def __init__(self, picture, cell_colors, cell, tiles, cells, k=32, axes=(0, 1)):
        self.picture = picture.convert("RGB")
        self.cell_colors = cell_colors
        self.cell = cell
        self.tiles = tiles
        self.cells = cells
        self.tree = KDTree(tiles.colors)
        self.k = min(k, len(tiles))
        self.ax, self.ay = axes
        self.hidden = ({0, 1, 2} - set(axes)).pop()

        scale = PIC_W / self.picture.width
        self.pic_scale = scale
        self.pic_small = self.picture.resize((PIC_W, round(self.picture.height * scale)),
                                             Image.Resampling.LANCZOS)
        t = self.tree
        sp = t.sorted_points
        self.dot_x = PLOT_X + sp[:, self.ax] / 255 * PLOT
        self.dot_y = PLOT_Y + PLOT - sp[:, self.ay] / 255 * PLOT
        self.dot_rgb = [tuple(int(round(v)) for v in c) for c in sp]
        self.pos_of = np.empty(len(t), np.intp)          # tile id -> position in tree order
        self.pos_of[t.order] = np.arange(len(t))
        self.depth = np.zeros(t.node_count, np.intp)
        for node in range(t.node_count):
            if t.left[node] >= 0:
                self.depth[t.left[node]] = self.depth[t.right[node]] = self.depth[node] + 1
        self.leaves = [int(n) for n in np.flatnonzero(t.left < 0)]
        self._thumbs = {}

    # ---------------------------------------------------------------- helpers
    def px(self, v):
        return PLOT_X + v / 255 * PLOT

    def py(self, v):
        return PLOT_Y + PLOT - v / 255 * PLOT

    def node_rect(self, node):
        lo, hi = self.tree.lo[node], self.tree.hi[node]
        return [self.px(lo[self.ax]), self.py(hi[self.ay]), self.px(hi[self.ax]), self.py(lo[self.ay])]

    def node_range(self, node):
        return slice(int(self.tree.start[node]), int(self.tree.end[node]))

    def box_d2_shown(self, node, q):
        """Box distance using only the two channels on screen."""
        axes = [self.ax, self.ay]
        lo, hi = self.tree.lo[node][axes], self.tree.hi[node][axes]
        gap = np.maximum(lo - q[axes], 0) + np.maximum(q[axes] - hi, 0)
        return float((gap ** 2).sum())

    def thumb(self, tile_id, size):
        key = (tile_id, size)
        if key not in self._thumbs:
            im = Image.fromarray(self.tiles.images[tile_id])
            self._thumbs[key] = im.resize((size, size), Image.Resampling.LANCZOS)
        return self._thumbs[key]

    def blank(self):
        n = len(self.tree)
        return dict(caption="", subtitle="", cell=None, dots=1.0, faint=list(self.leaves),
                    styles={}, dim=np.zeros(n), measured=np.zeros(n, bool), rings=[],
                    winner=None, radius=None, checks=(0, 0), ruled_out=None, top=[])

    # ---------------------------------------------------------------- timeline
    def states(self):
        yield from self.intro()
        for i, (label, rc) in enumerate(self.cells):
            yield from self.search(i, label, rc)

    def intro(self):
        n = len(self.tree)
        s = dict(self.blank(), faint=[], subtitle=f"{n} photos",
                 caption=f"Each of the {n} photos is a dot at its average colour.")
        for f in range(seconds(2.0)):
            yield dict(s, dots=min(1.0, f / seconds(0.7)))
        s["caption"] = ("The k-d tree cuts them in half again and again, each time across "
                        "red, green or blue, whichever is most spread out.")
        for depth in range(int(self.depth.max()) + 1):
            nodes = np.flatnonzero(self.depth == depth)
            styles = {int(nd): (WHITE, 2) for nd in nodes}
            for _ in range(seconds(0.45)):
                yield dict(s, styles=styles)
        s["caption"] = (f"That leaves {len(self.leaves)} small boxes of at most "
                        f"{self.tree.leaf_size} photos. Each box knows its own edges.")
        for _ in range(seconds(1.8)):
            yield dict(s, faint=list(self.leaves))

    def search(self, i, label, rc):
        # The first cell plays at teaching pace; later ones faster, since the
        # steps are familiar by then.
        pace = 1.0 if i == 0 else 0.6

        def seconds(s):
            return max(1, round(s * pace * FPS))

        t, k = self.tree, self.k
        color = self.cell_colors[rc]
        tr = t.trace(color, k)
        rgb = tuple(int(round(v)) for v in color)
        s = dict(self.blank(), cell=(rc, rgb),
                 subtitle=f"Cell {i + 1} of {len(self.cells)}: {label}")

        s["caption"] = (f"This cell is {label}, colour {rgb}. Which of the {len(t)} photos "
                        f"is closest in colour? (We keep the {k} closest for the repeat rule.)")
        for _ in range(seconds(2.2)):
            yield s

        # Stage 1: walk down, then step back up to the seed box.
        s["caption"] = (f"Walk down the tree: at each cut, go to the side this colour is on, "
                        f"while the box still holds at least {k} photos.")
        for j, node in enumerate(tr.path):
            styles = {nd: (WHITE, 1) for nd in tr.path[:j]}
            styles[node] = (WHITE, 3)
            for _ in range(seconds(0.5)):
                yield dict(s, styles=styles)
        seed = slice(int(t.start[tr.seed]), int(t.end[tr.seed]))
        n_seed = seed.stop - seed.start
        s["styles"] = {tr.seed: (SEED, 3)}
        s["caption"] = (f"Step back up one level, to a box of {n_seed} photos, and measure "
                        f"the colour distance to every one of them.")
        for _ in range(seconds(0.8)):
            yield s
        frames = seconds(1.2)
        for f in range(frames + 1):
            m = round(n_seed * f / frames)
            measured = s["measured"].copy()
            measured[seed.start:seed.start + m] = True
            yield dict(s, measured=measured, checks=(m, 0))
            if f == frames:
                s["measured"], s["checks"] = measured, (m, 0)

        # The circle.
        r = tr.radius
        s["caption"] = (f"The {ordinal(k)} closest of those is {r:.0f} away. So the {k} closest of "
                        f"all {len(t)} must be within {r:.0f} of this colour: inside the circle.")
        frames = seconds(1.2)
        for f in range(frames + 1):
            yield dict(s, radius=r * ease(f / frames))
        s["radius"] = r
        for _ in range(seconds(1.2)):
            yield s

        # Stage 2: rule out boxes, level by level.
        ruled = {}                        # node -> outline colour, kept to the end
        dim = s["dim"].copy()
        for level_no, level in enumerate(tr.levels):
            outs = [nd for nd, inside in level if not inside]
            ins = [nd for nd, inside in level if inside]
            hidden = [nd for nd in outs if self.box_d2_shown(nd, tr.cell) <= r * r]
            gone = sum(t.end[nd] - t.start[nd] for nd in outs)
            if outs:
                cap = (f"Level {level_no}: {len(level)} box{'es' if len(level) > 1 else ''} checked. "
                       f"{len(outs)} lie{'s' if len(outs) == 1 else ''} wholly outside the circle, "
                       f"so {gone} photos are ruled out without being measured.")
                if hidden:
                    cap += f" Blue outline: near here, but too far in {CHANNELS[self.hidden]}."
            else:
                cap = (f"Level {level_no}: {len(level)} box{'es' if len(level) > 1 else ''} checked. "
                       f"Every one reaches the circle, so look inside.")
            s["caption"] = cap
            look = {nd: (WHITE, 2) for nd in ins + outs}
            for _ in range(seconds(0.35)):
                yield dict(s, styles={**{nd: (c, 1) for nd, c in ruled.items()}, **look})
            frames = seconds(0.55 if outs else 0.35)
            start_dim = dim.copy()
            for nd in outs:
                ruled[nd] = HIDDEN if nd in hidden else OUT
            for f in range(frames + 1):
                a = ease(f / frames)
                dim = start_dim.copy()
                for nd in outs:
                    rg = self.node_range(nd)
                    dim[rg] = np.maximum(dim[rg], a)
                styles = {nd: (c, 2 if c == HIDDEN else 1) for nd, c in ruled.items()}
                styles.update({nd: (KEEP, 2) for nd in ins})
                yield dict(s, dim=dim, styles=styles)
            s["dim"] = dim
            if outs:
                for _ in range(seconds(0.9 + 0.5 * bool(hidden))):
                    yield dict(s, styles=styles)
        ruled_styles = {nd: (c, 2 if c == HIDDEN else 1) for nd, c in ruled.items()}

        # Stage 3: measure the surviving leaves.
        n_leaf = sum(t.end[nd] - t.start[nd] for nd in tr.leaves)
        s["styles"] = {**ruled_styles, **{nd: (KEEP, 3) for nd in tr.leaves}}
        s["caption"] = (f"Only {len(tr.leaves)} small boxes reach the circle. Their {n_leaf} "
                        f"photos are the only ones left to measure.")
        for _ in range(seconds(1.6)):
            yield s
        per_leaf = max(2, seconds(1.6) // len(tr.leaves))
        checks = 0
        for nd in tr.leaves:
            measured = s["measured"].copy()
            measured[self.node_range(nd)] = True
            checks += int(t.end[nd] - t.start[nd])
            s["measured"], s["checks"] = measured, (n_seed, checks)
            s["styles"] = {**s["styles"], nd: (WHITE, 3)}
            for _ in range(per_leaf):
                yield s
            s["styles"] = {**s["styles"], nd: (KEEP, 3)}

        # The answer.
        winner = int(tr.ids[0])
        total = tr.measured
        never = int((~s["measured"]).sum())
        s.update(rings=[int(self.pos_of[i]) for i in tr.ids], winner=int(self.pos_of[winner]),
                 top=[int(i) for i in tr.ids], ruled_out=never)
        s["caption"] = (f"Closest: {self.tiles.names[winner]}, {tr.dists[0]:.0f} away. "
                        f"{total} colour distances measured instead of {len(t)}; "
                        f"{never} photos were never looked at.")
        for _ in range(seconds(3.5)):
            yield s

    # ---------------------------------------------------------------- drawing
    def render(self, s):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        t = self.tree
        n = len(t)

        d.text((30, 16), "How the k-d tree finds a tile", font=font(34), fill=TEXT)
        d.text((30, 58), s["subtitle"], font=font(20), fill=MUTED)

        # Left: the picture with the cell marked.
        im.paste(self.pic_small, (PIC_X, PIC_Y))
        if s["cell"]:
            (r, c), rgb = s["cell"]
            x0, y0, x1, y1 = (v * self.pic_scale for v in cell_box(
                self.picture.height, self.picture.width, self.cell, r, c))
            d.rectangle([PIC_X + x0 - 4, PIC_Y + y0 - 4, PIC_X + x1 + 4, PIC_Y + y1 + 4],
                        outline=(0, 0, 0), width=5)
            d.rectangle([PIC_X + x0 - 3, PIC_Y + y0 - 3, PIC_X + x1 + 3, PIC_Y + y1 + 3],
                        outline=WHITE, width=3)

        # Left: cell colour -> closest photo, and the k closest.
        sy = PIC_Y + self.pic_small.height + 14
        if s["cell"]:
            rgb = s["cell"][1]
            d.text((30, sy), "this cell", font=font(18), fill=MUTED)
            d.rectangle([30, sy + 24, 180, sy + 174], fill=rgb, outline=(110, 110, 120))
            d.text((30, sy + 180), f"{rgb}", font=font(17), fill=MUTED)
            d.line([194, sy + 99, 214, sy + 99], fill=MUTED, width=3)
            d.polygon([(214, sy + 92), (224, sy + 99), (214, sy + 106)], fill=MUTED)
            d.text((236, sy), "closest photo", font=font(18), fill=MUTED)
            if s["top"]:
                win = s["top"][0]
                im.paste(self.thumb(win, 150), (236, sy + 24))
                d.rectangle([235, sy + 23, 387, sy + 175], outline=WIN, width=2)
                d.text((236, sy + 180), self.tiles.names[win], font=font(17), fill=MUTED)
                d.text((410, sy), f"the {len(s['top'])} closest, for the repeat rule",
                       font=font(16), fill=MUTED)
                for j, tid in enumerate(s["top"][:32]):
                    tx, ty = 410 + (j % 8) * 40, sy + 24 + (j // 8) * 40
                    im.paste(self.thumb(tid, 38), (tx, ty))
            else:
                d.rectangle([236, sy + 24, 386, sy + 174], outline=(70, 70, 80), width=2)
                d.text((296, sy + 76), "?", font=font(44), fill=(90, 90, 100))

        # Left: the running count.
        seed_checks, leaf_checks = s["checks"]
        checks = seed_checks + leaf_checks
        cy = 790
        d.text((30, cy - 8), "colour distances measured", font=font(18), fill=MUTED)
        d.text((30, cy + 14), f"{checks}", font=font(44), fill=TEXT)
        d.text((30 + d.textlength(f"{checks}", font=font(44)) + 8, cy + 30), f"of {n}",
               font=font(22), fill=MUTED)
        ruled_out = s["ruled_out"]
        if ruled_out is None:
            ruled_out = int(((s["dim"] > 0.5) & ~s["measured"]).sum())
        if ruled_out:
            d.text((330, cy + 28), f"ruled out without measuring: {ruled_out}",
                   font=font(20), fill=NOTE)
        bar_y, bar_w = 866, 700
        d.rectangle([30, bar_y, 30 + bar_w, bar_y + 10], fill=(40, 40, 46))
        x = 30
        for count, colour in ((seed_checks, SEED), (leaf_checks, KEEP)):
            if count:
                w = bar_w * count / n
                d.rectangle([x, bar_y, x + w, bar_y + 10], fill=colour)
                x += w
        d.text((30, 882), f"Tessera  |  {COPYRIGHT}", font=font(13), fill=(100, 100, 110))

        # Right: note about the flattened view.
        note = (f"Flattened view: {CHANNELS[self.ax]} across, {CHANNELS[self.ay]} up. "
                f"{CHANNELS[self.hidden].capitalize()} is hidden, so the circle is the shadow of a "
                f"ball, and a box can touch it here yet be too far away in "
                f"{CHANNELS[self.hidden]}. Those boxes are outlined in blue.")
        for j, line in enumerate(wrap(d, note, font(17), PLOT)):
            d.text((PLOT_X, 12 + j * 22), line, font=font(17), fill=NOTE)

        # Right: the plot.
        d.rectangle([PLOT_X - 1, PLOT_Y - 1, PLOT_X + PLOT + 1, PLOT_Y + PLOT + 1],
                    fill=(26, 26, 31), outline=(60, 60, 70))
        for v in (0, 128, 255):
            d.text((self.px(v) - 8, PLOT_Y + PLOT + 6), str(v), font=font(14), fill=MUTED)
            d.text((PLOT_X - 34, self.py(v) - 8), str(v), font=font(14), fill=MUTED)
        d.text((PLOT_X + PLOT - 40, PLOT_Y + PLOT + 6), CHANNELS[self.ax], font=font(15), fill=TEXT)
        d.text((PLOT_X - 46, PLOT_Y - 24), CHANNELS[self.ay], font=font(15), fill=TEXT)

        if s["radius"] and s["cell"]:
            layer = Image.new("RGBA", (PLOT, PLOT), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            rgb = s["cell"][1]
            cx, cy2 = rgb[self.ax] / 255 * PLOT, PLOT - rgb[self.ay] / 255 * PLOT
            rad = s["radius"] / 255 * PLOT
            ld.ellipse([cx - rad, cy2 - rad, cx + rad, cy2 + rad], fill=(255, 255, 255, 24),
                       outline=(255, 255, 255, 220), width=2)
            base = im.crop((PLOT_X, PLOT_Y, PLOT_X + PLOT, PLOT_Y + PLOT)).convert("RGBA")
            im.paste(Image.alpha_composite(base, layer).convert("RGB"), (PLOT_X, PLOT_Y))

        # Dots: dimmed first, then the rest, then rings.
        a = s["dots"]
        dim = s["dim"]
        measured = s["measured"]
        rad = 4
        order = np.argsort(dim > 0.5, kind="stable")[::-1]
        for p in order:
            col = self.dot_rgb[p]
            f = dim[p] * 0.78
            if f:
                col = tuple(int(c * (1 - f) + b * f) for c, b in zip(col, (26, 26, 31)))
            if a < 1:
                col = tuple(int(c * a + b * (1 - a)) for c, b in zip(col, (26, 26, 31)))
            x, y = self.dot_x[p], self.dot_y[p]
            if measured[p]:
                outline = (230, 230, 230) if dim[p] < 0.5 else (95, 95, 100)
            else:
                lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
                outline = (110, 110, 120) if lum < 60 and f < 0.5 else None
            d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col, outline=outline)

        # Boxes: faint structure, then the highlighted ones.
        for node in s["faint"]:
            if node not in s["styles"]:
                d.rectangle(self.node_rect(node), outline=FAINT, width=1)
        for node, (colour, width) in sorted(s["styles"].items(), key=lambda kv: kv[1][1]):
            d.rectangle(self.node_rect(node), outline=colour, width=width)

        for p in s["rings"]:
            x, y = self.dot_x[p], self.dot_y[p]
            d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=WHITE, width=2)
        if s["winner"] is not None:
            x, y = self.dot_x[s["winner"]], self.dot_y[s["winner"]]
            d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=WIN, width=3)

        if s["cell"]:
            rgb = s["cell"][1]
            x, y = self.px(rgb[self.ax]), self.py(rgb[self.ay])
            d.line([x - 18, y, x - 10, y], fill=WHITE, width=2)
            d.line([x + 10, y, x + 18, y], fill=WHITE, width=2)
            d.line([x, y - 18, x, y - 10], fill=WHITE, width=2)
            d.line([x, y + 10, x, y + 18], fill=WHITE, width=2)
            d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=rgb, outline=WHITE, width=2)

        # Right: what's happening now.
        for j, line in enumerate(wrap(d, s["caption"], font(20), PLOT)[:3]):
            d.text((PLOT_X, PLOT_Y + PLOT + 24 + j * 23), line, font=font(20), fill=TEXT)
        return im


def smoothstep(lo, hi, x):
    t = min(1.0, max(0.0, (x - lo) / (hi - lo)))
    return t * t * (3 - 2 * t)


def smoother(t):
    return t * t * t * (t * (6 * t - 15) + 10)


def cell_point(picture_xy, height, width, cell):
    """A point in picture pixels -> the centre of the grid cell it falls in,
    in cell units (for MosaicView)."""
    rows, cols = height // cell, width // cell
    top, left = (height - rows * cell) // 2, (width - cols * cell) // 2
    c = min(cols - 1, max(0, int((picture_xy[0] - left) // cell)))
    r = min(rows - 1, max(0, int((picture_xy[1] - top) // cell)))
    return c + 0.5, r + 0.5


class ZoomScene:
    """Scene 2: fly into the mosaic and back out, drawn by MosaicView.

    targets: [(label, (x, y) in cells), ...] to dive into, in order.
    end_fill: how much of the frame height one photo fills at the bottom.
    """

    def __init__(self, view, targets, end_fill=0.72, dive=7.0, back=4.5, hold=2.0):
        self.view = view
        self.targets = targets
        self.z0 = view.fit_zoom(W, H)
        self.z1 = end_fill * H
        self.home = (view.cols / 2, view.rows / 2)
        self.timing = dict(dive=dive, back=back, hold=hold)

    def dive_path(self, target, secs):
        """Camera positions from the whole picture down to one photo."""
        n = seconds(secs)
        (hx, hy), (tx, ty) = self.home, target
        ox, oy = (hx - tx) * self.z0, (hy - ty) * self.z0      # target's screen offset at start
        path = []
        for f in range(n):
            e = smoother(f / (n - 1))
            zoom = math.exp(math.log(self.z0) + (math.log(self.z1) - math.log(self.z0)) * e)
            path.append((tx + ox * (1 - e) / zoom, ty + oy * (1 - e) / zoom, zoom))
        return path

    def states(self):
        hx, hy = self.home
        t = self.timing
        for _ in range(seconds(1.5)):
            yield dict(cx=hx, cy=hy, zoom=self.z0, label="")
        for i, (label, target) in enumerate(self.targets):
            down = self.dive_path(target, t["dive"])
            for cx, cy, zoom in down:
                yield dict(cx=cx, cy=cy, zoom=zoom, label=label)
            for _ in range(seconds(t["hold"])):
                yield dict(cx=down[-1][0], cy=down[-1][1], zoom=down[-1][2], label=label)
            if i < len(self.targets) - 1:
                for cx, cy, zoom in reversed(self.dive_path(target, t["back"])):
                    yield dict(cx=cx, cy=cy, zoom=zoom, label="")
                for _ in range(seconds(1.0)):
                    yield dict(cx=hx, cy=hy, zoom=self.z0, label="")

    def render(self, s):
        im, info = self.view.render(s["cx"], s["cy"], s["zoom"], W, H)
        self.last_info = info
        d = ImageDraw.Draw(im)
        fw, fh = self.view.full_size
        small = dict(font=font(15), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((16, 12), f"Tessera  |  {self.view.cols} x {self.view.rows} = "
               f"{self.view.cols * self.view.rows:,} photos  |  at full size {fw:,} x {fh:,} px "
               f"({fw * fh / 1e9:.2f} gigapixels), never built", fill=(225, 225, 225), **small)
        if s["label"]:
            d.text((16, 34), f"into {s['label']}", fill=(225, 225, 225), **small)
        zoom = s["zoom"]
        line = (f"zoom {zoom / self.z0:,.1f}x   one photo = {zoom:,.0f} px   "
                f"tiles drawn {info['tiles']:,}   from {info['level']} px copies")
        if zoom > self.view.full:
            line += f"   (photo enlarged {zoom / self.view.full:.1f}x past its {self.view.full} px)"
        d.text((16, H - 30), line, fill=(225, 225, 225), **small)
        d.text((W - 16, H - 30), COPYRIGHT, fill=(170, 170, 170), anchor="ra", **small)
        return im


CURSOR = [(0, 0), (0, 25), (6, 19), (11, 30), (16, 28), (11, 17), (19, 17)]


class ViewerScene:
    """Scene 3: the viewer, driven by a scripted mouse through the same
    ViewerController the window uses. The cursor is drawn in.

    beak: (x, y) in cells, where the mouse scrolls in.
    """

    def __init__(self, controller, beak, zoom_to=48.0):
        self.ctl = controller
        self.beak = beak
        self.zoom_to = zoom_to
        self.times = {"quick": [], "sharp": []}
        self.card = None

    def states(self):
        ctl = self.ctl
        frame_no = [0]
        cursor = [W * 0.86, H * 0.86]
        pressed = [False]

        def now():
            return frame_no[0] / FPS

        def emit():
            state = dict(now=now(), cursor=tuple(cursor), pressed=pressed[0])
            frame_no[0] += 1
            return state

        def hold(secs):
            for _ in range(seconds(secs)):
                yield emit()

        def glide(to, secs):
            start, n = tuple(cursor), seconds(secs)
            for i in range(1, n + 1):
                e = smoother(i / n)
                cursor[:] = [start[0] + (to[0] - start[0]) * e, start[1] + (to[1] - start[1]) * e]
                if pressed[0]:
                    ctl.drag(cursor[0], cursor[1], now())
                yield emit()

        yield from hold(1.2)                                   # the whole picture
        yield from glide(ctl.to_screen(*self.beak), 1.4)       # to the beak
        yield from hold(0.4)
        n = seconds(2.6)                                       # scroll in, mouse still
        steps = math.log(self.zoom_to / ctl.zoom) / math.log(1.25) / n
        for _ in range(n):
            ctl.scroll(cursor[0], cursor[1], steps, now())
            yield emit()
        yield from hold(1.1)                                   # settles, sharpens
        start = (cursor[0] + 140, H * 0.84)                    # drag up along the beak
        yield from glide(start, 0.6)
        ctl.press(cursor[0], cursor[1], now())
        pressed[0] = True
        yield from glide((start[0] - 70, H * 0.2), 3.0)
        ctl.release(cursor[0], cursor[1], now())
        pressed[0] = False
        yield from hold(0.8)
        r, c = ctl.cell_at(W * 0.42, H * 0.52)                 # click a photo
        yield from glide(ctl.to_screen(c + 0.5, r + 0.5), 0.9)
        ctl.press(cursor[0], cursor[1], now())
        ctl.release(cursor[0], cursor[1], now())
        self.card = ctl.card_info(*ctl.selected) if ctl.selected else None
        yield from hold(3.6)
        n = seconds(1.6)                                       # scroll back out a little
        for _ in range(n):
            ctl.scroll(cursor[0], cursor[1], -0.12, now())
            yield emit()
        yield from hold(0.5)
        ctl.double_click(cursor[0], cursor[1], now())          # and home
        yield from hold(2.2)

    def render(self, s):
        image, info = self.ctl.render(s["now"])
        if not info["cached"]:
            self.times["quick" if info["quick"] else "sharp"].append(info["ms"])
        image = image.copy()
        d = ImageDraw.Draw(image)
        small = dict(font=font(15), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((16, 12), "Tessera viewer: scroll zooms toward the mouse, drag pans, click a photo, "
               "double-click for the whole picture", fill=(225, 225, 225), **small)
        zoom = info["zoom"]
        line = (f"zoom {info['zoom_x']:,.1f}x   one photo = {zoom:,.0f} px   tiles drawn "
                f"{info['tiles']:,}   {'quick draw (moving)' if info['quick'] else 'sharp'}")
        if zoom > self.ctl.view.full:
            line += f"   (photo enlarged {zoom / self.ctl.view.full:.1f}x past its {self.ctl.view.full} px)"
        d.text((16, H - 30), line, fill=(225, 225, 225), **small)
        d.text((W - 16, H - 30), COPYRIGHT, fill=(170, 170, 170), anchor="ra", **small)
        x, y = s["cursor"]
        if s["pressed"]:
            d.ellipse([x - 14, y - 14, x + 14, y + 14], outline=(255, 210, 60), width=2)
        d.polygon([(x + px, y + py) for px, py in CURSOR], fill=(255, 255, 255), outline=(0, 0, 0),
                  width=2)
        return image


def launch_schedule(n, start=1.5, singles=6, single_gap=0.45, single_flight=1.6,
                    flood_end=10.0, flood_flight=0.9):
    """When each of n copies takes off, and how long it flies. The first
    `singles` go one at a time; the rest launch at a steadily rising rate
    (the k-th of m leaves at sqrt(k/m) of the way through the flood).
    Returns (launch times, flight durations)."""
    launch, flight = np.empty(n), np.empty(n)
    k = min(singles, n)
    launch[:k] = start + single_gap * np.arange(k)
    flight[:k] = single_flight
    m = n - k
    if m:
        flood_start = start + single_gap * k
        launch[k:] = flood_start + (flood_end - flood_start) * np.sqrt(np.arange(1, m + 1) / m)
        flight[k:] = flood_flight
    return launch, flight


class BuildScene:
    """Scene 4: the colour-sorted wall of photos, then copies flying to their
    cells until the mosaic is complete; grout fades in; hold."""

    def __init__(self, choice, cell_colors, tiles, seed=7, grout_fade=0.8, hold=2.0):
        from .look import style_tiles
        from .mosaic import assemble
        from .tiles import color_order
        from .viewport import shrink_all

        self.choice = np.asarray(choice)
        rows, cols = self.choice.shape
        n_tiles = len(tiles)
        # The wall: photos in colour order, slots as big as will fill the frame.
        best = max(range(1, n_tiles + 1),
                   key=lambda c: min(W / c, H / math.ceil(n_tiles / c)))
        self.wall_cols = best
        self.wall_rows = math.ceil(n_tiles / best)
        self.slot = int(min(W / self.wall_cols, H / self.wall_rows))
        wx0 = (W - self.wall_cols * self.slot) // 2
        wy0 = (H - self.wall_rows * self.slot) // 2
        slot_of = np.empty(n_tiles, np.intp)
        slot_of[color_order(tiles.colors)] = np.arange(n_tiles)
        self.wall_xy = np.stack([wx0 + (slot_of % self.wall_cols) * self.slot,
                                 wy0 + (slot_of // self.wall_cols) * self.slot], axis=1)
        wall_tiles = shrink_all(tiles.images, self.slot)
        self.wall = Image.new("RGB", (W, H), BG)
        for t in range(n_tiles):
            self.wall.paste(Image.fromarray(wall_tiles[t]), tuple(int(v) for v in self.wall_xy[t]))
        self.blank = Image.new("RGB", (W, H), BG)

        # The mosaic: whole-pixel cells so landed photos never leave seams.
        self.cell = int(min(W // cols, H // rows))
        self.ox, self.oy = (W - cols * self.cell) // 2, (H - rows * self.cell) // 2
        self.rect = (self.ox, self.oy, self.ox + cols * self.cell, self.oy + rows * self.cell)
        plain = shrink_all(tiles.images, self.cell)
        styled = shrink_all(np.concatenate([style_tiles(tiles.images[i:i + 64])
                                            for i in range(0, n_tiles, 64)]), self.cell)
        self.small = plain
        self.final_plain = Image.fromarray(assemble(plain, self.choice))
        self.final_styled = Image.fromarray(assemble(styled, self.choice))
        self.flyers = shrink_all(tiles.images, min(tiles.images.shape[1], 2 * self.slot))
        self._sized = {}

        # Who flies when: six singles of different colours first, then the rest
        # leave the wall roughly in its colour order (with some jitter), so the
        # bird assembles colour by colour: reds to the body, then on round.
        rng = np.random.default_rng(seed)
        shuffled = list(rng.permutation(rows * cols))
        firsts = []
        for family in ("red", "green", "yellow", "blue", "white", "black"):
            for idx in shuffled:
                if idx not in firsts and color_family(cell_colors.reshape(-1, 3)[idx]) == family:
                    firsts.append(idx)
                    break
        rest = np.setdiff1d(np.arange(rows * cols), firsts)
        key = slot_of[self.choice.reshape(-1)[rest]] / n_tiles + rng.uniform(-0.1, 0.1, len(rest))
        self.order = np.concatenate([np.array(firsts, np.intp), rest[np.argsort(key)]])
        self.singles = len(firsts)
        self.launch, self.flight = launch_schedule(len(self.order), singles=self.singles)
        self.land = self.launch + self.flight
        r, c = np.divmod(self.order, cols)
        self.dst = np.stack([self.ox + c * self.cell, self.oy + r * self.cell], axis=1).astype(float)
        self.tile = self.choice.reshape(-1)[self.order]
        self.src = self.wall_xy[self.tile].astype(float)
        self.grout_start = float(self.land.max()) + 0.25
        self.grout_end = self.grout_start + grout_fade
        self.duration = self.grout_end + hold
        self._reset_layer()

    def _reset_layer(self):
        self.layer = Image.new("RGB", (self.rect[2] - self.rect[0], self.rect[3] - self.rect[1]), BG)
        self.mask = Image.new("L", self.layer.size, 0)
        self.landed = 0
        self.layer_time = -1.0

    def flyer(self, tile, size):
        key = (tile, size)
        if key not in self._sized:
            self._sized[key] = Image.fromarray(self.flyers[tile]).resize(
                (size, size), Image.Resampling.BILINEAR)
        return self._sized[key]

    def states(self):
        for f in range(seconds(self.duration)):
            yield dict(t=f / FPS)

    def render(self, s):
        t = s["t"]
        if t < self.layer_time:
            self._reset_layer()
        self.layer_time = t
        # Land everything whose flight has ended, onto the mosaic layer.
        while self.landed < len(self.order) and self.land[self.landed_order()] <= t:
            i = self.landed_order()
            x, y = (int(v) - o for v, o in zip(self.dst[i], (self.ox, self.oy)))
            self.layer.paste(Image.fromarray(self.small[self.tile[i]]), (x, y))
            self.mask.paste(255, (x, y, x + self.cell, y + self.cell))
            self.landed += 1
        done = self.landed / len(self.order)

        # The wall: full at first, dimming once copies start to leave, gone at the end.
        start = self.launch[0]
        wall_a = 1.0 - 0.45 * smoothstep(start - 0.3, start + 1.5, t)
        wall_a *= 1.0 - smoothstep(0.35, 1.0, done)
        im = Image.blend(self.blank, self.wall, wall_a) if wall_a < 1 else self.wall.copy()
        canvas_a = 0.72 * smoothstep(start - 0.3, start + 1.2, t)
        if canvas_a > 0:                                    # the darker patch the bird forms on
            area = im.crop(self.rect)
            im.paste(Image.blend(area, Image.new("RGB", area.size, BG), canvas_a), self.rect[:2])

        if t >= self.grout_start:
            g = smoothstep(self.grout_start, self.grout_end, t)
            im.paste(Image.blend(self.final_plain, self.final_styled, g), self.rect[:2])
        else:
            im.paste(self.layer, self.rect[:2], self.mask)

        # Copies in flight, earliest first so later ones pass over them.
        d = ImageDraw.Draw(im)
        flying = np.flatnonzero((self.launch <= t) & (t < self.land))
        for i in flying:
            e = smoother((t - self.launch[i]) / self.flight[i])
            (sx, sy), (ex, ey) = self.src[i], self.dst[i]
            dist = math.hypot(ex - sx, ey - sy)
            mx, my = (sx + ex) / 2, (sy + ey) / 2 - 0.25 * dist   # arc upward: lift off
            x = (1 - e) ** 2 * sx + 2 * (1 - e) * e * mx + e ** 2 * ex
            y = (1 - e) ** 2 * sy + 2 * (1 - e) * e * my + e ** 2 * ey
            single = i < self.singles
            if single:     # the first few: big, outlined and shadowed, easy to follow
                base = self.slot + (self.cell - self.slot) * e
                size = base * (1 + 1.1 * math.sin(math.pi * e))
            else:          # the flood: shrinks to cell size early, barely swells
                base = self.slot + (self.cell - self.slot) * smoother(min(1.0, e / 0.6))
                size = base * (1 + 0.12 * math.sin(math.pi * e))
            size = max(1, round(size))
            grow = (size - base) / 2
            px, py = round(x - grow), round(y - grow)
            if single:
                lift = round(10 * math.sin(math.pi * e))
                d.rectangle([px + lift, py + lift, px + lift + size, py + lift + size], fill=(6, 6, 8))
                d.rectangle([px - 2, py - 2, px + size + 1, py + size + 1], fill=(245, 245, 245))
            im.paste(self.flyer(self.tile[i], size), (px, py))

        small = dict(font=font(15), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((W - 16, H - 30), COPYRIGHT, fill=(170, 170, 170), anchor="ra", **small)
        # The header fades out with the grout coming in, so the held shot is clean.
        header_a = 1.0 - smoothstep(self.grout_start, self.grout_end, t)
        if header_a > 0:
            clean = im.copy() if header_a < 1 else None
            placed = int((self.land <= t).sum())
            d.text((16, 12), f"Tessera: {len(self.order):,} copies of {len(self.small)} photos "
                   f"finding their places   |   placed {placed:,}", fill=(225, 225, 225), **small)
            if clean is not None:
                im = Image.blend(clean, im, header_a)
        return im

    def landed_order(self):
        """Index (into self.order) of the next copy to land."""
        if not hasattr(self, "_by_landing"):
            self._by_landing = np.argsort(self.land, kind="stable")
        return self._by_landing[self.landed]


def write_frames(states, render, folder, limit=None):
    """Render each state and save it as folder/frame_00000.png, frame_00001.png, ...
    Old frame_*.png files in the folder are removed first. Frames identical to
    the one before are copied rather than encoded again. Returns the count."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()
    prev_bytes = prev_path = None
    count = 0
    for state in states:
        if limit is not None and count >= limit:
            break
        image = render(state)
        path = folder / f"frame_{count:05d}.png"
        data = image.tobytes()
        if data == prev_bytes:
            shutil.copyfile(prev_path, path)
        else:
            image.save(path)
            prev_bytes, prev_path = data, path
        count += 1
    return count


def cell_label(rgb):
    return f"a {color_family(rgb)} cell"
