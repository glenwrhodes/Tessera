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
from .layout import side_by_side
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
    t0 = time.perf_counter()
    if args.spread == 0:
        choice, fallbacks = match_brute(colors, tiles.colors), 0
        how = "closest only"
    else:
        candidates, _ = k_nearest_brute(colors, tiles.colors, args.near)
        choice, fallbacks = pick_spread(candidates, args.spread)
        how = f"closest {args.near}, no repeat within {args.spread} cells"
    match_ms = (time.perf_counter() - t0) * 1000

    image = Image.fromarray(assemble(tiles.images, choice))
    out_path = Path(args.out) if args.out else Path("out") / f"{src.stem}_mosaic.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)

    used = Counter(choice.ravel().tolist())
    print(f"{src.name}: {cols} x {rows} cells, {len(tiles)} tiles at {args.tile}px "
          f"-> {out_path} ({image.width}x{image.height})")
    print(f"matching (brute force, {how}): {match_ms:.1f} ms"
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
    m.add_argument("--compare", action="store_true",
                   help="also write <out>_compare.png (closest-only vs this) and print the colour cost")
    m.add_argument("--out", help="output PNG (default out/<name>_mosaic.png)")
    m.set_defaults(func=cmd_mosaic)

    c = sub.add_parser("check", help="start up and exit without opening a window")
    c.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
