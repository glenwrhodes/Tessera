"""Command line: python -m tessera <command>."""

import argparse
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import COPYRIGHT, __version__
from .grid import cell_averages, cell_size_for, paint_cells
from .frames import (FPS, H, W, BuildScene, SearchScene, ViewerScene, ZoomScene, cell_label,
                     cell_point, pick_cells, write_frames)
from .grid import cell_box
from .viewer import ViewerController, run_window
from .viewport import MosaicView
from .kdtree import KDTree
from .layout import side_by_side
from .look import style_tiles
from .race import race
from .mosaic import (TREE_FROM, assemble, choose_tiles, color_error, k_nearest_brute,
                     match_brute, near_repeats, pick_spread)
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
    slack = None if args.slack < 0 else args.slack
    t0 = time.perf_counter()
    choice, fallbacks, search = choose_tiles(colors, tiles.colors, args.near, args.spread,
                                             slack, args.search)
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
    print(f"matching ({how}): search by {search_name} + repeat rule {(t2 - t0) * 1000:.0f} ms"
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


def build_big_view(picture, tiles, cols, near=32):
    """Match the picture at `cols` across and wrap it in a MosaicView.
    Returns (view, cell colours, cell size, seconds matching, seconds copies)."""
    pixels = np.asarray(picture)
    cell = cell_size_for(pixels.shape[1], cols)
    colors = cell_averages(pixels, cell)
    t0 = time.perf_counter()
    choice, _, _ = choose_tiles(colors, tiles.colors, near)
    t1 = time.perf_counter()
    view = MosaicView(choice, tiles.images)
    return view, colors, cell, t1 - t0, time.perf_counter() - t1


def frames_viewer(args, picture, tiles):
    w, h = picture.size
    view, colors, cell, t_match, t_copies = build_big_view(picture, tiles, args.cols or 240, args.near)
    ctl = ViewerController(view, tiles, colors, W, H)
    # The macaw's beak: from the pale upper mandible down toward the tip.
    beak = cell_point((0.222 * w, 0.25 * h), h, w, cell)
    scene = ViewerScene(ctl, beak)
    count = write_frames(scene.states(), scene.render, args.folder, args.max_frames)
    quick, sharp = (np.array(scene.times[k]) for k in ("quick", "sharp"))
    print(f"scene 3 (viewer): {count} frames, {count / FPS:.1f} s at {FPS} fps, {W}x{H} -> {args.folder}")
    print(f"  matching {t_match:.1f} s, tile copies {t_copies:.1f} s")
    print(f"  frame time while moving (quick draw): median {np.median(quick):.0f} ms, "
          f"slowest {quick.max():.0f} ms over {len(quick)} frames")
    print(f"  frame time once still (sharp draw):  median {np.median(sharp):.0f} ms, "
          f"slowest {sharp.max():.0f} ms over {len(sharp)} redraws; other still frames reuse the last picture")
    if scene.card:
        c = scene.card
        print(f"  clicked cell {c['row']},{c['col']}: {c['name']}, photo {c['tile_rgb']} vs cell "
              f"{c['cell_rgb']}, {c['distance']:.1f} apart")
    return 0


def frames_build(args, picture, tiles):
    pixels = np.asarray(picture)
    colors = cell_averages(pixels, cell_size_for(pixels.shape[1], args.cols or 60))
    choice, _, _ = choose_tiles(colors, tiles.colors, args.near)
    scene = BuildScene(choice, colors, tiles)
    t0 = time.perf_counter()
    count = write_frames(scene.states(), scene.render, args.folder, args.max_frames)
    rows, cols = choice.shape
    print(f"scene 4 (build): {count} frames, {count / FPS:.1f} s at {FPS} fps, {W}x{H} -> {args.folder} "
          f"({(time.perf_counter() - t0) / max(count, 1) * 1000:.0f} ms per frame)")
    print(f"  wall: {scene.wall_cols} x {scene.wall_rows} slots of {scene.slot} px; mosaic {cols} x {rows} "
          f"cells of {scene.cell} px; last copy lands at {scene.land.max():.1f} s, grout by "
          f"{scene.grout_end:.1f} s")
    return 0


def app_dir():
    """Where the app's files live: next to Tessera.exe when packaged, else the
    project folder. The sample picture and photos are found from here."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


SAMPLE_PICTURE = str(app_dir() / "pictures" / "macaw.jpg")
SAMPLE_TILES = str(app_dir() / "photos")


def hide_own_console():
    """When Tessera.exe was double-clicked, Windows made a console just for it;
    close that once the window is up. A console shared with a terminal stays."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return False
    import ctypes
    kernel32 = ctypes.windll.kernel32
    attached = (ctypes.c_uint * 4)()
    if kernel32.GetConsoleProcessList(attached, 4) != 1:
        return False
    kernel32.FreeConsole()
    sys.stdout = sys.stderr = open(os.devnull, "w")
    return True


def cmd_view(args):
    tiles = load_tiles(args.tiles, size=args.photo_size)
    if len(tiles) == 0:
        print(f"no pictures found in {args.tiles}", file=sys.stderr)
        return 1
    with Image.open(args.picture) as im:
        picture = im.convert("RGB")
    width, height = (int(v) for v in args.size.lower().split("x"))
    print(f"Tessera {__version__}  {COPYRIGHT}")
    print("matching and building tile copies...")
    view, colors, _, t_match, t_copies = build_big_view(picture, tiles, args.cols, args.near)
    controller = ViewerController(view, tiles, colors, width, height)
    print(f"ready in {t_match + t_copies:.1f} s: scroll to zoom, drag to pan, click a photo, "
          f"double-click or 0 for the whole picture")
    if os.environ.get("TESSERA_HEADLESS"):
        # Everything up to the window: draw the first frame, and make sure
        # tkinter and its Tk library are there. No window is opened.
        import tkinter
        image, info = controller.render(time.monotonic() + 1)
        tk_dir = os.environ.get("TK_LIBRARY")
        tk_ok = tk_dir is None or Path(tk_dir, "tk.tcl").is_file()
        print(f"viewer ready (headless, no window): first frame {image.size[0]}x{image.size[1]}, "
              f"{info['tiles']:,} tiles; tkinter {tkinter.TkVersion}, Tk library "
              f"{'found' if tk_ok else 'MISSING'}")
        return 0 if tk_ok else 1
    hidden = hide_own_console()
    try:
        run_window(controller)
    except Exception:
        if not hidden:
            raise
        Path("tessera-error.txt").write_text(traceback.format_exc())
        return 1
    return 0


def frames_zoom(args, picture, tiles):
    pixels = np.asarray(picture)
    h, w = pixels.shape[:2]
    view, colors, cell, m_secs, c_secs = build_big_view(picture, tiles, args.cols or 240, args.near)
    choice = view.choice
    t0, t1, t2 = 0.0, m_secs, m_secs + c_secs

    # Dive targets: the eye and a yellow feather, found on the 60-across grid.
    coarse = cell_size_for(w, 60)
    picks = dict(pick_cells(cell_averages(pixels, coarse)))

    def centre(rc):
        x0, y0, x1, y1 = cell_box(h, w, coarse, *rc)
        return (x0 + x1) / 2, (y0 + y1) / 2

    def most_detailed_near(point):
        """The cell within one step of `point` whose photo has the most detail,
        so a dive doesn't end on a flat, near-black photo."""
        c, r = int(point[0]), int(point[1])
        near = [(rr, cc) for rr in range(max(0, r - 1), min(view.rows, r + 2))
                for cc in range(max(0, c - 1), min(view.cols, c + 2))]
        rr, cc = max(near, key=lambda rc: tiles.images[choice[rc]].std())
        return cc + 0.5, rr + 0.5

    targets = [("the eye", most_detailed_near(cell_point(centre(picks["the eye"]), h, w, cell))),
               ("the yellow wing",
                most_detailed_near(cell_point(centre(picks["a yellow feather"]), h, w, cell)))]
    scene = ZoomScene(view, targets)
    render_times = []

    def timed_render(state):
        t = time.perf_counter()
        image = scene.render(state)
        render_times.append(time.perf_counter() - t)
        return image

    t3 = time.perf_counter()
    count = write_frames(scene.states(), timed_render, args.folder, args.max_frames)
    total = time.perf_counter() - t3
    fw, fh = view.full_size
    rt = np.array(render_times) * 1000
    print(f"scene 2 (zoom): {count} frames, {count / FPS:.1f} s at {FPS} fps, {W}x{H} -> {args.folder}")
    print(f"  mosaic: {view.cols} x {view.rows} = {view.cols * view.rows:,} photos; at full size "
          f"{fw:,} x {fh:,} px = {fw * fh / 1e9:.2f} gigapixels ({fw * fh * 3 / 1e9:.1f} GB as raw RGB), never built")
    print(f"  matching {t1 - t0:.1f} s, tile copies {view.sizes} px built in {t2 - t1:.1f} s")
    print(f"  one frame: render median {np.median(rt):.0f} ms, slowest {rt.max():.0f} ms; "
          f"with PNG saving {total / count * 1000:.0f} ms per frame on average")
    for label, (x, y) in targets:
        print(f"  dive into {label}: cell {int(y)},{int(x)}")
    return 0


def cmd_frames(args):
    tiles = load_tiles(args.tiles, size=args.photo_size)
    if len(tiles) == 0:
        print(f"no pictures found in {args.tiles}", file=sys.stderr)
        return 1
    with Image.open(args.picture) as im:
        picture = im.convert("RGB")
    if args.scene == "zoom":
        return frames_zoom(args, picture, tiles)
    if args.scene == "viewer":
        return frames_viewer(args, picture, tiles)
    if args.scene == "build":
        return frames_build(args, picture, tiles)
    pixels = np.asarray(picture)
    cell = cell_size_for(pixels.shape[1], args.cols or 60)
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

    # The viewport: draw a whole view and a close-up of the same made-up tiles.
    view = MosaicView(rng.integers(0, 200, (30, 40)), fake.images.repeat(4, 1).repeat(4, 2))
    wide, wide_info = view.render(20, 15, view.fit_zoom(W, H), W, H)
    close, close_info = view.render(20.5, 15.5, 500, W, H)
    ok = ok and wide.size == close.size == (W, H)
    ok = ok and wide_info["tiles"] == 1200 and close_info["tiles"] <= 16

    # The viewer controller: zoom toward a point, click a photo, draw.
    fake_cells = np.random.default_rng(8).uniform(0, 255, (30, 40, 3))
    ctl = ViewerController(view, fake, fake_cells, 640, 400)
    before = ctl.to_world(100, 80)
    ctl.scroll(100, 80, 6, now=1.0)
    ok = ok and np.allclose(ctl.to_world(100, 80), before)
    quick_img, quick_info = ctl.render(1.05)          # just after moving: quick
    ctl.press(320, 200, 2.0)
    ok = ok and ctl.release(320, 200, 2.0) == "click" and ctl.selected is not None
    sharp_img, sharp_info = ctl.render(3.0)           # still, with a card: sharp
    ok = ok and quick_info["quick"] and not sharp_info["quick"] and sharp_img.size == (640, 400)

    # The sample picture and photos that ship with the app.
    sample = "missing"
    if Path(SAMPLE_PICTURE).is_file() and Path(SAMPLE_TILES).is_dir():
        with Image.open(SAMPLE_PICTURE) as im:
            sample_size = im.size
        sample_tiles = load_tiles(SAMPLE_TILES, size=8)
        sample = f"{Path(SAMPLE_PICTURE).name} {sample_size[0]}x{sample_size[1]} + {len(sample_tiles)} photos"
        ok = ok and len(sample_tiles) > 0
    else:
        ok = False

    print(f"Tessera {__version__} check: {'ok' if ok else 'FAILED'} "
          f"({cols}x{rows} cells, {len(tiles)} tiles, mosaic in memory, no window; sample: {sample})")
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
    f.add_argument("--picture", default=SAMPLE_PICTURE, help="default: the sample macaw")
    f.add_argument("--tiles", default=SAMPLE_TILES, help="tile folder (default: the 800 sample photos)")
    f.add_argument("--scene", choices=["search", "zoom", "viewer", "build"], default="search",
                   help="search: how the k-d tree finds a tile; zoom: fly into the big mosaic; "
                        "viewer: the viewer driven by a scripted mouse; build: photos fly from "
                        "the colour-sorted wall into the mosaic")
    f.add_argument("--cols", type=int,
                   help="cells across (default 60 for search and build, 240 for zoom and viewer)")
    f.add_argument("--photo-size", type=int, default=160,
                   help="size the photos are loaded at (default 160, their full size)")
    f.add_argument("--near", type=int, default=32, help="closest tiles kept per cell (default 32)")
    f.add_argument("--cells", type=parse_cell, nargs="+", metavar="ROW,COL",
                   help="cells to follow (default: a red, a yellow, background leaves, the eye)")
    f.add_argument("--max-frames", type=int, help="stop after this many frames (for quick looks)")
    f.set_defaults(func=cmd_frames)

    v = sub.add_parser("view", help="open the zoomable viewer window")
    v.add_argument("--picture", default=SAMPLE_PICTURE, help="default: the sample macaw")
    v.add_argument("--tiles", default=SAMPLE_TILES, help="tile folder (default: the 800 sample photos)")
    v.add_argument("--cols", type=int, default=240, help="cells across (default 240)")
    v.add_argument("--near", type=int, default=32, help="closest tiles kept per cell (default 32)")
    v.add_argument("--photo-size", type=int, default=160, help="photo size to load (default 160)")
    v.add_argument("--size", default="1400x860", help="window size (default 1400x860)")
    v.set_defaults(func=cmd_view)

    c = sub.add_parser("check", help="start up and exit without opening a window")
    c.set_defaults(func=cmd_check)

    if argv is None:
        argv = sys.argv[1:]
    if not argv:                     # no arguments (e.g. a double-click): the viewer
        argv = ["view"]
    if hasattr(sys.stdout, "reconfigure"):
        # Piped or redirected output (CI logs, files) is written as UTF-8.
        piped = not sys.stdout.isatty()
        sys.stdout.reconfigure(errors="replace", **({"encoding": "utf-8"} if piped else {}))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
