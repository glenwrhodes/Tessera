"""Command line: python -m tessera <command>."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import COPYRIGHT, __version__
from .grid import cell_averages, cell_size_for, paint_cells
from .frames import FPS, H, W, SearchScene, cell_label, pick_cells, write_frames
from .kdtree import KDTree
from .layout import side_by_side
from .look import style_tiles
from .race import race
from .mosaic import (assemble, color_error, k_nearest_brute, match_brute,
                     near_repeats, pick_spread)
from .tiles import (FAMILY_ORDER, color_order, contact_sheet, family_counts,
                    load_tiles, tileset_from_images)


def flat_mosaic(picture, cols):
    """Picture (PIL image) -> (flat-cell PIL image, rows, cols, cell size)."""
    pixels = np.asarray(picture.convert("RGB"))
    cell = cell_size_for(pixels.shape[1], cols)
    colors = cell_averages(pixels, cell)
    out = Image.fromarray(paint_cells(colors, cell))
    return out, colors.shape[0], colors.shape[1], cell


def cmd_build(args):
    src = Path(args.picture)
    out_path = Path(args.out) if args.out else Path("out") / f"{src.stem}_flat.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as picture:
        image, rows, cols, cell = flat_mosaic(picture, args.cols)
    image.save(out_path)
    print(f"{src.name}: {cols} x {rows} cells of {cell}px -> {out_path} "
          f"({image.width}x{image.height})")
    return 0


def cmd_index(args):
    folder = Path(args.folder)
    tiles = load_tiles(folder, size=args.thumb)
    if len(tiles) == 0:
        print(f"no pictures found in {folder}", file=sys.stderr)
        return 1
    out_path = Path(args.out) if args.out else Path("out") / f"{folder.name}_index.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = contact_sheet(tiles, cols=args.cols, thumb=args.thumb)
    sheet.save(out_path)
    print(f"{folder}: {len(tiles)} tiles indexed -> {out_path} "
          f"({sheet.width}x{sheet.height})")
    counts = family_counts(tiles.colors)
    for name in FAMILY_ORDER:
        n = counts[name]
        print(f"  {name:<7}{n:>4}  {'#' * round(60 * n / len(tiles))}")
    return 0


TREE_FROM = 600      # with --search auto, use the k-d tree from this many tiles up
                     # (measured crossover: brute wins below ~400 tiles, tree above ~800)


def cmd_race(args):
    folder = Path(args.tiles)
    photos = load_tiles(folder, size=8).colors
    with Image.open(args.picture) as picture:
        pixels = np.asarray(picture.convert("RGB"))
    made_up = np.random.default_rng(2026).uniform(0, 255, (args.big, 3))
    cases = []
    for cols in args.cols:
        cells = cell_averages(pixels, cell_size_for(pixels.shape[1], cols))
        cases.append((cells, photos, f"{len(photos)} photos"))
    cells = cell_averages(pixels, cell_size_for(pixels.shape[1], max(args.cols)))
    cases.append((cells, made_up, f"{args.big:,} made-up"))

    print(f"Race: k = {args.k} nearest tiles per cell, best of {args.repeats} "
          f"alternating runs (anything over 10 s runs once)\n")
    head = f"{'cells':>16}  {'tiles':>17}  {'brute':>9}  {'tree':>9}  {'build':>7}"
    head += f"  {'textbook':>9}" if args.textbook else ""
    print(head + f"  {'winner':>14}  same tiles")
    fmt = lambda s: f"{s * 1000:,.0f} ms" if s < 10 else f"{s:,.1f} s"
    all_same = True
    for cells, tiles, label in cases:
        r = race(cells, tiles, args.k, args.repeats, args.textbook)
        all_same &= r["same"]
        grid = f"{cells.shape[1]} x {cells.shape[0]} = {cells.shape[0] * cells.shape[1]:,}"
        tree_total = r["tree"] + r["build"]
        ratio = r["brute"] / tree_total
        winner = (f"tree {ratio:.1f}x" if ratio >= 1.1 else
                  f"brute {1 / ratio:.1f}x" if ratio <= 1 / 1.1 else "tie")
        line = f"{grid:>16}  {label:>17}  {fmt(r['brute']):>9}  {fmt(r['tree']):>9}  {fmt(r['build']):>7}"
        line += f"  {fmt(r['textbook']):>9}" if args.textbook else ""
        print(line + f"  {winner:>14}  {'yes' if r['same'] else 'NO'}")
    return 0 if all_same else 1


def cmd_mosaic(args):
    src, folder = Path(args.picture), Path(args.tiles)
    tiles = load_tiles(folder, size=args.tile)
    if len(tiles) == 0:
        print(f"no pictures found in {folder}", file=sys.stderr)
        return 1
    with Image.open(src) as picture:
        pixels = np.asarray(picture.convert("RGB"))
    cell = cell_size_for(pixels.shape[1], args.cols)
    colors = cell_averages(pixels, cell)

    rows, cols = colors.shape[:2]
    search = args.search
    if search == "auto":
        search = "tree" if len(tiles) >= TREE_FROM else "brute"
    k = 1 if args.spread == 0 else args.near
    t0 = time.perf_counter()
    if search == "tree":
        candidates, dists = KDTree(tiles.colors).query(colors, k)
    else:
        candidates, dists = k_nearest_brute(colors, tiles.colors, k)
    t1 = time.perf_counter()
    slack = None if args.slack < 0 else args.slack
    choice, fallbacks = pick_spread(candidates, args.spread, dists, slack)
    t2 = time.perf_counter()
    how = ("closest only" if args.spread == 0
           else f"closest {args.near}, no repeat within {args.spread} cells"
           + ("" if slack is None else f" unless {slack:g} worse, never touching"))

    faces = tiles.images if args.plain else style_tiles(tiles.images)
    image = Image.fromarray(assemble(faces, choice))
    out_path = Path(args.out) if args.out else Path("out") / f"{src.stem}_mosaic.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)

    used = Counter(choice.ravel().tolist())
    print(f"{src.name}: {cols} x {rows} cells, {len(tiles)} tiles at {args.tile}px "
          f"-> {out_path} ({image.width}x{image.height})")
    search_name = "k-d tree" if search == "tree" else "brute force"
    print(f"matching ({how}): search by {search_name} {(t1 - t0) * 1000:.0f} ms, "
          f"repeat rule {(t2 - t1) * 1000:.0f} ms"
          + (f", {fallbacks} cells had to repeat" if fallbacks else ""))
    print(f"different tiles used: {len(used)} of {len(tiles)}")
    print("most used: " + ", ".join(f"{tiles.names[i]} x{n}" for i, n in used.most_common(5)))

    if args.compare:
        plain = match_brute(colors, tiles.colors)
        print(f"\n{'':24}{'closest only':>14}{'with rule':>12}")
        rows_out = [("different tiles used", lambda ch: len(set(ch.ravel().tolist())))]
        rows_out.append(("most uses of one tile", lambda ch: max(Counter(ch.ravel().tolist()).values())))
        rows_out.append(("cells touching a twin", lambda ch: near_repeats(ch, 1)))
        r = max(args.spread, 1)
        rows_out.append((f"twin within {r} cells", lambda ch: near_repeats(ch, r)))
        for label, fn in rows_out:
            print(f"{label:24}{fn(plain):>14}{fn(choice):>12}")
        e0, e1 = (color_error(colors, tiles.colors, ch) for ch in (plain, choice))
        for label, fn in [("colour error mean", np.mean), ("colour error median", np.median),
                          ("colour error 90th pct", lambda e: np.percentile(e, 90)),
                          ("colour error worst", np.max)]:
            print(f"{label:24}{fn(e0):>14.1f}{fn(e1):>12.1f}")
        changed = choice != plain
        print(f"cells that changed tile: {changed.sum()} of {choice.size}; "
              f"their error went {e0[changed].mean():.1f} -> {e1[changed].mean():.1f}")
        cmp_path = out_path.with_name(out_path.stem + "_compare.png")
        side_by_side([Image.fromarray(assemble(tiles.images, plain)), image],
                     ["Before: closest tile only",
                      f"After: {how}"]).save(cmp_path)
        print(f"before/after -> {cmp_path}")
    return 0


def parse_cell(text):
    try:
        r, c = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"cells look like row,col (got {text!r})")
    return r, c


def cmd_frames(args):
    tiles = load_tiles(args.tiles, size=160)
    if len(tiles) == 0:
        print(f"no pictures found in {args.tiles}", file=sys.stderr)
        return 1
    with Image.open(args.picture) as im:
        picture = im.convert("RGB")
    pixels = np.asarray(picture)
    cell = cell_size_for(pixels.shape[1], args.cols)
    colors = cell_averages(pixels, cell)
    if args.cells:
        rows, cols = colors.shape[:2]
        for r, c in args.cells:
            if not (0 <= r < rows and 0 <= c < cols):
                print(f"cell {r},{c} is outside the {rows} x {cols} grid", file=sys.stderr)
                return 1
        cells = [(cell_label(colors[r, c]), (r, c)) for r, c in args.cells]
    else:
        cells = pick_cells(colors)
    scene = SearchScene(picture, colors, cell, tiles, cells, k=args.near)
    t0 = time.perf_counter()
    count = write_frames(scene.states(), scene.render, args.folder, args.max_frames)
    print(f"scene 1 (search): {count} frames, {count / FPS:.1f} s at {FPS} fps, {W}x{H} "
          f"-> {args.folder} (took {time.perf_counter() - t0:.0f} s)")
    for label, (r, c) in cells:
        print(f"  cell {r},{c}: {label}, colour {tuple(int(round(v)) for v in colors[r, c])}")
    return 0


def cmd_check(args):
    """Start up, run the pipeline in memory, exit. Never opens a window."""
    # A synthetic picture: left half red, right half blue, 120x60.
    pixels = np.zeros((60, 120, 3), np.uint8)
    pixels[:, :60] = (200, 30, 30)
    pixels[:, 60:] = (30, 30, 200)
    image, rows, cols, cell = flat_mosaic(Image.fromarray(pixels), 12)
    ok = (rows, cols, cell) == (6, 12, 10) and image.size == (120, 60)
    ok = ok and image.getpixel((5, 5)) == (200, 30, 30)

    # Three made-up tiles, indexed and laid out in memory.
    tiles = tileset_from_images(
        [Image.new("RGB", (40, 30), c) for c in ((0, 0, 255), (255, 0, 0), (0, 255, 0))],
        ["blue", "red", "green"], size=16)
    order = [tiles.names[i] for i in color_order(tiles.colors)]
    sheet = contact_sheet(tiles, cols=3, thumb=16)
    ok = ok and order == ["red", "green", "blue"] and sheet.width > 0

    # A tiny mosaic of the red/blue picture from those tiles.
    choice = match_brute(cell_averages(pixels, 10), tiles.colors)
    mosaic = assemble(tiles.images, choice)
    ok = ok and mosaic.shape == (6 * 16, 12 * 16, 3)
    ok = ok and tiles.names[choice[0, 0]] == "red" and tiles.names[choice[0, -1]] == "blue"

    # The repeat rule on a flat grey picture: 13 choices, radius 2 -> no twins.
    greys = np.repeat(np.arange(0, 260, 10, dtype=float)[:, None], 3, axis=1)
    candidates, _ = k_nearest_brute(np.full((8, 8, 3), 128.0), greys, 13)
    spread, fallbacks = pick_spread(candidates, 2)
    ok = ok and fallbacks == 0 and near_repeats(spread, 2) == 0

    # The k-d tree must pick exactly what brute force picks.
    rng = np.random.default_rng(5)
    points, queries = rng.uniform(0, 255, (3000, 3)), rng.uniform(0, 255, (40, 50, 3))
    tree_i, tree_d = KDTree(points).query(queries, 8)
    brute_i, brute_d = k_nearest_brute(queries, points, 8)
    ok = ok and np.array_equal(tree_i, brute_i) and np.array_equal(tree_d, brute_d)

    # Frame mode: build the search scene on made-up tiles and draw three frames
    # in memory (nothing is written, nothing is shown).
    fake = tileset_from_images([Image.new("RGB", (8, 8), tuple(int(v) for v in c))
                                for c in rng.uniform(0, 255, (200, 3))],
                               [f"t{i}" for i in range(200)], size=8)
    pic = Image.fromarray(np.random.default_rng(6).integers(0, 255, (80, 120, 3), dtype=np.uint8))
    pic_colors = cell_averages(np.asarray(pic), 10)
    scene = SearchScene(pic, pic_colors, 10, fake, pick_cells(pic_colors)[:2], k=8)
    states = list(scene.states())
    frames = [scene.render(states[j]) for j in (0, len(states) // 2, -1)]
    ok = ok and len(states) > 100 and all(f.size == (W, H) for f in frames)

    print(f"Tessera {__version__} check: {'ok' if ok else 'FAILED'} "
          f"({cols}x{rows} cells, {len(tiles)} tiles, mosaic in memory, no window)")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tessera", description="Photo mosaic maker. " + COPYRIGHT)
    parser.add_argument("--version", action="version",
                        version=f"Tessera {__version__}  {COPYRIGHT}")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="paint a picture as flat average-colour cells")
    b.add_argument("picture")
    b.add_argument("--cols", type=int, default=60, help="cells across (default 60)")
    b.add_argument("--out", help="output PNG (default out/<name>_flat.png)")
    b.set_defaults(func=cmd_build)

    i = sub.add_parser("index", help="index a tile folder and lay it out by colour")
    i.add_argument("folder")
    i.add_argument("--cols", type=int, default=32, help="photos per row (default 32)")
    i.add_argument("--thumb", type=int, default=48, help="thumbnail size in px (default 48)")
    i.add_argument("--out", help="output PNG (default out/<folder>_index.png)")
    i.set_defaults(func=cmd_index)

    m = sub.add_parser("mosaic", help="build a photo mosaic of a picture from a tile folder")
    m.add_argument("picture")
    m.add_argument("tiles", help="folder of tile pictures")
    m.add_argument("--cols", type=int, default=60, help="cells across (default 60)")
    m.add_argument("--tile", type=int, default=32, help="tile size in px (default 32)")
    m.add_argument("--near", type=int, default=32,
                   help="how many of the closest tiles each cell may choose from (default 32)")
    m.add_argument("--spread", type=int, default=3,
                   help="no photo repeats within this many cells; 0 = closest tile only (default 3)")
    m.add_argument("--slack", type=float, default=10,
                   help="a cell may break the spread rule when the best allowed tile is this "
                        "much worse in colour (RGB distance); -1 = never (default 10)")
    m.add_argument("--plain", action="store_true", help="no grout or bevel, just the photos")
    m.add_argument("--compare", action="store_true",
                   help="also write <out>_compare.png (closest-only vs this) and print the colour cost")
    m.add_argument("--search", choices=["auto", "brute", "tree"], default="auto",
                   help=f"how to find the nearest tiles; auto = k-d tree from {TREE_FROM} tiles up")
    m.add_argument("--out", help="output PNG (default out/<name>_mosaic.png)")
    m.set_defaults(func=cmd_mosaic)

    r = sub.add_parser("race", help="race brute force against the k-d tree")
    r.add_argument("picture")
    r.add_argument("tiles", help="folder of tile pictures")
    r.add_argument("--cols", type=int, nargs="+", default=[60, 240],
                   help="grid widths to race with the photos (default 60 240)")
    r.add_argument("--big", type=int, default=50_000,
                   help="size of the made-up tile set, raced at the widest grid (default 50000)")
    r.add_argument("--k", type=int, default=32, help="nearest tiles per cell (default 32)")
    r.add_argument("--repeats", type=int, default=3, help="runs per contender (default 3)")
    r.add_argument("--textbook", action="store_true",
                   help="also time the one-cell-at-a-time tree search")
    r.set_defaults(func=cmd_race)

    f = sub.add_parser("frames", help="draw the video scenes to numbered PNG files (no window)")
    f.add_argument("folder", help="folder for frame_00000.png ... (old frame_*.png are removed)")
    f.add_argument("--picture", default="pictures/macaw.jpg", help="default pictures/macaw.jpg")
    f.add_argument("--tiles", default="photos", help="tile folder (default photos)")
    f.add_argument("--cols", type=int, default=60, help="cells across (default 60)")
    f.add_argument("--near", type=int, default=32, help="closest tiles kept per cell (default 32)")
    f.add_argument("--cells", type=parse_cell, nargs="+", metavar="ROW,COL",
                   help="cells to follow (default: a red, a yellow, background leaves, the eye)")
    f.add_argument("--max-frames", type=int, help="stop after this many frames (for quick looks)")
    f.set_defaults(func=cmd_frames)

    c = sub.add_parser("check", help="start up and exit without opening a window")
    c.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
