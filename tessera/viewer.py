"""The zoomable viewer.

ViewerController holds all of the behaviour: it takes mouse and key events
(with the time they happened) and returns a picture. The tkinter window at
the bottom is only a shell that forwards events and shows the pictures, so
everything can be tested, and filmed, without opening a window.

    scroll            zoom toward the mouse (the point under it stays put)
    drag              pan
    click a photo     a card with the photo, its name and colours
    double-click, 0   back to the whole picture
    Escape            close the card
"""

import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import COPYRIGHT

SETTLE = 0.2          # seconds without movement before the sharp redraw
CLICK_SLOP = 4        # a press and release closer than this (px) is a click
ZOOM_STEP = 1.25      # zoom per wheel notch
BG = (18, 18, 22)

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.load_default(size=size)
    return _fonts[size]


class ViewerController:
    def __init__(self, view, tiles, cell_colors, width, height):
        """view: MosaicView. tiles: the TileSet behind it (names, images, colors).
        cell_colors: rows x cols x 3, the colour each cell wanted."""
        self.view = view
        self.tiles = tiles
        self.cell_colors = cell_colors
        self.width, self.height = width, height
        self.selected = None              # (row, col) with a card open
        self.last_change = -math.inf      # when the view last moved
        self._press = None
        self._cache_key = self._cache = None
        self.home()

    # ------------------------------------------------------------ geometry
    @property
    def fit(self):
        return self.view.fit_zoom(self.width, self.height)

    @property
    def zoom_limits(self):
        return self.fit * 0.8, self.view.full * 4.0

    def to_world(self, x, y):
        """Screen pixel -> mosaic position in cells."""
        return (self.cx + (x - self.width / 2) / self.zoom,
                self.cy + (y - self.height / 2) / self.zoom)

    def to_screen(self, wx, wy):
        return (self.width / 2 + (wx - self.cx) * self.zoom,
                self.height / 2 + (wy - self.cy) * self.zoom)

    def cell_at(self, x, y):
        wx, wy = self.to_world(x, y)
        if 0 <= wx < self.view.cols and 0 <= wy < self.view.rows:
            return int(wy), int(wx)
        return None

    def _clamp_centre(self):
        self.cx = min(max(self.cx, 0.0), float(self.view.cols))
        self.cy = min(max(self.cy, 0.0), float(self.view.rows))

    # ------------------------------------------------------------ events
    def resize(self, width, height, now=0.0):
        self.width, self.height = max(1, width), max(1, height)
        self.last_change = now

    def home(self, now=-math.inf):
        self.cx, self.cy = self.view.cols / 2, self.view.rows / 2
        self.zoom = self.fit
        self.selected = None
        self.last_change = now

    def scroll(self, x, y, steps, now):
        """Zoom by ZOOM_STEP ** steps toward screen point (x, y)."""
        wx, wy = self.to_world(x, y)
        lo, hi = self.zoom_limits
        self.zoom = min(max(self.zoom * ZOOM_STEP ** steps, lo), hi)
        # Put the same mosaic point back under the cursor.
        self.cx = wx - (x - self.width / 2) / self.zoom
        self.cy = wy - (y - self.height / 2) / self.zoom
        self.last_change = now

    def press(self, x, y, now):
        self._press = (x, y, self.cx, self.cy, False)

    def drag(self, x, y, now):
        if self._press is None:
            return
        x0, y0, cx0, cy0, moved = self._press
        if moved or abs(x - x0) > CLICK_SLOP or abs(y - y0) > CLICK_SLOP:
            self._press = (x0, y0, cx0, cy0, True)
            self.cx = cx0 - (x - x0) / self.zoom
            self.cy = cy0 - (y - y0) / self.zoom
            self._clamp_centre()
            self.last_change = now

    def release(self, x, y, now):
        """Returns 'click' or 'drag'. A click opens (or closes) a card."""
        if self._press is None:
            return None
        self.drag(x, y, now)
        moved = self._press[4]
        self._press = None
        if moved:
            return "drag"
        self.selected = self.cell_at(x, y)
        return "click"

    def double_click(self, x, y, now):
        self.home(now)

    def key(self, name, now):
        if name == "0":
            self.home(now)
        elif name == "Escape":
            self.selected = None

    # ------------------------------------------------------------ drawing
    def is_moving(self, now):
        return now - self.last_change < SETTLE

    def card_info(self, row, col):
        tile = int(self.view.choice[row, col])
        tile_rgb = self.tiles.colors[tile]
        cell_rgb = self.cell_colors[row, col]
        return dict(row=row, col=col, tile=tile, name=self.tiles.names[tile],
                    tile_rgb=tuple(int(round(v)) for v in tile_rgb),
                    cell_rgb=tuple(int(round(v)) for v in cell_rgb),
                    distance=float(np.sqrt(((tile_rgb - cell_rgb) ** 2).sum())))

    def render(self, now):
        """The picture for this moment: a quick draw while the view is moving,
        a sharp one once it has been still for SETTLE seconds."""
        quick = self.is_moving(now)
        key = (self.cx, self.cy, self.zoom, self.width, self.height, quick, self.selected)
        if key == self._cache_key:
            return self._cache[0], dict(self._cache[1], cached=True)
        t = time.perf_counter()
        if quick:
            # Half the resolution, a cheaper filter, no crossfade; stretched up.
            hw, hh = max(1, self.width // 2), max(1, self.height // 2)
            small, info = self.view.render(self.cx, self.cy, self.zoom * hw / self.width, hw, hh,
                                           resample=Image.Resampling.BILINEAR, crossfade=False)
            image = small.resize((self.width, self.height), Image.Resampling.BILINEAR)
        else:
            image, info = self.view.render(self.cx, self.cy, self.zoom, self.width, self.height)
        if self.selected is not None:
            self._draw_card(image)
        info = dict(info, quick=quick, ms=(time.perf_counter() - t) * 1000, cached=False,
                    zoom=self.zoom, zoom_x=self.zoom / self.fit)
        self._cache_key, self._cache = key, (image, info)
        return image, info

    def _draw_card(self, image):
        r, c = self.selected
        d = ImageDraw.Draw(image)
        # Outline the chosen photo where it sits in the mosaic.
        x0, y0 = self.to_screen(c, r)
        x1, y1 = self.to_screen(c + 1, r + 1)
        d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(0, 0, 0), width=4)
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(255, 210, 60), width=2)

        info = self.card_info(r, c)
        w, h = 380, 290
        cx0, cy0 = self.width - w - 16, 16
        d.rounded_rectangle([cx0, cy0, cx0 + w, cy0 + h], radius=10,
                            fill=(24, 24, 30), outline=(90, 90, 100))
        photo = Image.fromarray(self.tiles.images[info["tile"]])
        if photo.width != 160:
            photo = photo.resize((160, 160), Image.Resampling.LANCZOS)
        image.paste(photo, (cx0 + 14, cy0 + 14))
        tx = cx0 + 188
        d.text((tx, cy0 + 14), info["name"], font=font(18), fill=(240, 240, 240))
        d.text((tx, cy0 + 40), f"cell {r}, {c}", font=font(15), fill=(150, 150, 160))
        for j, (label, rgb) in enumerate((("photo average", info["tile_rgb"]),
                                          ("cell wanted", info["cell_rgb"]))):
            y = cy0 + 70 + j * 50
            d.rectangle([tx, y, tx + 40, y + 40], fill=rgb, outline=(110, 110, 120))
            d.text((tx + 50, y + 2), label, font=font(15), fill=(150, 150, 160))
            d.text((tx + 50, y + 20), f"{rgb}", font=font(15), fill=(230, 230, 230))
        d.text((tx, cy0 + 176), f"{info['distance']:.1f} apart", font=font(20),
               fill=(255, 210, 60))
        d.text((cx0 + 14, cy0 + 196), "colour distance in RGB (0 = identical,",
               font=font(14), fill=(150, 150, 160))
        d.text((cx0 + 14, cy0 + 214), "441 = black vs white)", font=font(14), fill=(150, 150, 160))
        d.text((cx0 + 14, cy0 + 252), "Esc closes  |  double-click: whole picture",
               font=font(14), fill=(120, 120, 130))


def run_window(controller, title="Tessera"):
    """Open the viewer window (blocks until it is closed)."""
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title(f"{title}  |  {COPYRIGHT}")
    canvas = tk.Canvas(root, width=controller.width, height=controller.height,
                       highlightthickness=0, background="#121216")
    canvas.pack(fill="both", expand=True)
    state = dict(photo=None, item=None, pending=None)

    def show():
        image, _ = controller.render(time.monotonic())
        state["photo"] = ImageTk.PhotoImage(image)
        if state["item"] is None:
            state["item"] = canvas.create_image(0, 0, anchor="nw", image=state["photo"])
        else:
            canvas.itemconfigure(state["item"], image=state["photo"])
        if controller.is_moving(time.monotonic()):      # come back to sharpen
            if state["pending"] is not None:
                root.after_cancel(state["pending"])
            state["pending"] = root.after(int(SETTLE * 1000) + 15, show)

    def now():
        return time.monotonic()

    def on_wheel(event):
        steps = event.delta / 120 if event.delta else (1 if event.num == 4 else -1)
        controller.scroll(event.x, event.y, steps, now())
        show()

    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-4>", on_wheel)
    canvas.bind("<Button-5>", on_wheel)
    canvas.bind("<ButtonPress-1>", lambda e: controller.press(e.x, e.y, now()))
    canvas.bind("<B1-Motion>", lambda e: (controller.drag(e.x, e.y, now()), show()))
    canvas.bind("<ButtonRelease-1>", lambda e: (controller.release(e.x, e.y, now()), show()))
    canvas.bind("<Double-Button-1>", lambda e: (controller.double_click(e.x, e.y, now()), show()))
    root.bind("<Key-0>", lambda e: (controller.key("0", now()), show()))
    root.bind("<Escape>", lambda e: (controller.key("Escape", now()), show()))
    canvas.bind("<Configure>", lambda e: (controller.resize(e.width, e.height, now()), show()))
    show()
    root.mainloop()
