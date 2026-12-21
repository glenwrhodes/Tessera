# Tessera

**A photo mosaic maker.** Tessera rebuilds a picture out of a folder of your own photos and sets them like real mosaic tiles, with grout and a bevel. Every photo keeps its own colours. You can zoom from the whole picture down to a single photo without the full-size mosaic ever being built.

**[Download Tessera for Windows](https://github.com/glenwrhodes/Tessera/releases/latest)** (64-bit Windows 10 or 11, no Python needed)

![The sample macaw as a mosaic: 2,301 copies of 800 photos, with grout](docs/mosaic.jpg)

## What it does

- **Reads a folder of photos** and works out each one's average colour.
- **Finds the closest photos for every cell** of the picture using its own k-d tree, written in NumPy.
- **Spreads the photos out.** No photo repeats within 3 cells, unless the nearest free photo is much worse in colour, and a photo never touches a copy of itself. So you get no stamp patterns, and bright colours stay bright.
- **Sets them as tiles:** a thin dark grout line and a slight bevel, lit from the top left. The grout fades out as you zoom away, so it never lays a grid over the picture. There's no tint: every photo shows its real colours.
- **Handles mosaics too big to build.** At 240 cells across, the sample is 43,520 photos; at their full 160 px that would be 40,960 × 27,200 px, 1.1 gigapixels. The viewer draws only what's on screen, from small copies of the photos when you're far out and from the full photos when you're close.
- **Writes video frames on its own:** four animated scenes saved straight to PNG files, with no window and no screen capture.

## Download and run

1. Download `Tessera-windows.zip` from the [latest release](https://github.com/glenwrhodes/Tessera/releases/latest) and unzip it.
2. Open the `Tessera` folder and double-click `Tessera.exe`. A console shows progress for a few seconds while it matches the photos and prepares the tiles. Then the viewer opens on the sample macaw and the console closes.
3. The app isn't code-signed, so Windows may show "Windows protected your PC". Click **More info**, then **Run anyway**.

## Your own picture and your own photos

Any folder of pictures works: JPEG, PNG, BMP, GIF, WebP or TIFF, any size. Each one is centre-cropped to a square. More photos and more variety of colour make a better mosaic; a few hundred is a good start. To see which colours your folder is short of, run `index` on it.

Open a terminal in the `Tessera` folder:

```
Tessera.exe view --picture C:\pics\portrait.jpg --tiles C:\pics\holiday
Tessera.exe mosaic C:\pics\portrait.jpg C:\pics\holiday --cols 120 --out portrait-mosaic.png
Tessera.exe index C:\pics\holiday
Tessera.exe --help
```

- **`view`** opens the zoomable viewer. `--cols` sets how many photos across (default 240) and `--size` the window size (default 1400x860).
- **`mosaic`** writes one PNG.
  - `--cols` sets cells across (default 60) and `--tile` the size of each photo in pixels (default 32).
  - `--spread` sets how far apart repeats must be (default 3; 0 means always the closest photo) and `--slack` when a cell may break that rule (default 10; -1 means never).
  - `--plain` leaves out the grout and bevel.
  - `--compare` also writes a before/after sheet and prints what the repeat rule cost in colour accuracy.
- **`index`** writes a contact sheet of the folder sorted by colour, each photo with a swatch of its average colour, and prints how many photos fall in each colour family.

To run from source instead, use `python -m tessera` wherever this says `Tessera.exe` (see [Building from source](#building-from-source)).

## Viewer controls

![The viewer: a clicked photo shows its card](docs/viewer.jpg)

| Do this | To |
| --- | --- |
| Scroll | Zoom toward the mouse; the point under the cursor stays put |
| Drag | Pan |
| Click a photo | Open its card: the photo, its file name, its average colour, the colour the cell wanted, and how far apart they are |
| Double-click, or press 0 | Go back to the whole picture |
| Esc, or click off the picture | Close the card |

While the picture is moving it draws a quicker, softer version, then sharpens once you stop.

## Frames for video

```
Tessera.exe frames C:\video\search --scene search
```

Each scene is written as numbered PNG files (`frame_00000.png`, …), 1600 × 900 at 30 frames a second. They're drawn entirely offscreen. Any old `frame_*.png` files in the folder are replaced.

| Scene | Length | What it shows |
| --- | --- | --- |
| `search` | about 80 s | How the k-d tree finds a photo for a red feather, a yellow feather, the leaves and the eye: boxes ruled out, circle, distances measured |
| `zoom` | 25 s | One continuous flight from the whole macaw into the eye, out again and into the yellow wing |
| `viewer` | 20 s | The viewer driven by a scripted mouse: scroll into the beak, drag, click a photo, back out |
| `build` | 14 s | 800 photos on a colour-sorted wall fly to their places until the bird is complete |

To make a video from them, use any video tool that takes a picture sequence, for example `ffmpeg -framerate 30 -i frame_%05d.png -pix_fmt yuv420p scene.mp4` (ffmpeg isn't included).

![The search scene: the k-d tree finds a photo for a red feather](docs/kdtree.jpg)

## The k-d tree race

Tessera's k-d tree is written from scratch in NumPy. It's raced against plain brute force (comparing every cell with every photo), and both always pick exactly the same photos, checked exactly, ties included.

The first, textbook version searched one cell at a time and lost badly: **5× slower than brute force at 60 cells across and 10× slower at 240.** Brute force compares a cell with all 800 photos in a single compiled NumPy step, while the textbook tree pays Python's per-step cost at every node it visits.

Rewritten to search all cells together, one tree level at a time, it **ties brute force on the 800 sample photos** (2.3 s against 2.5 s for 43,520 cells) and **wins 41× against 50,000 made-up colours** (3.3 s against 150 s). The crossover is between about 400 and 800 photos, so Tessera uses brute force below 600 photos and the tree from there up.

These times come from one laptop that was busy with other work. `Tessera.exe race pictures\macaw.jpg photos` runs the race again; the 50,000-colour brute-force run takes a few minutes.

## How it works

1. **Index:** every photo is cropped square and its average colour stored next to it.
2. **Cells:** the picture is cut into square cells and each cell's average colour worked out.
3. **Match:** the k-d tree finds each cell's 32 closest photos by colour.
4. **Spread:** cells are filled row by row, taking the closest photo not used within 3 cells, unless that one is more than 10 colour units worse than the best photo that merely doesn't touch a copy of itself.
5. **Look:** grout and bevel are added to the full-size photos, and the photos are kept at 160, 80, 40, 20, 10 and 5 px.
6. **Draw:** for any view, only the visible cells are assembled from the right size of copy and resized once to the screen. Near a change of copy size the two sizes are blended, so zooming never pops.

## Building from source

Python 3.14 with Pillow and NumPy:

```
python -m pip install -r requirements.txt
python -m unittest discover tests
python -m tessera check
python -m tessera
```

`check` starts up, runs every part of the app in memory (matching, the tree, the viewer's logic and the frame scenes), confirms the sample is there, and exits without opening a window. Running with no command opens the viewer on the sample.

Building the Windows zip needs PyInstaller (`requirements-build.txt`):

```
pwsh tools/build_windows.ps1
pwsh tools/verify_package.ps1
```

The second script unzips the package into an empty folder and, with no Python on the PATH, runs these from there: `check`, the no-arguments start (everything except opening the window), a mosaic and a few frames.

GitHub Actions does all of this on every push to `main`, on a clean Windows machine: it runs the tests and `check`, builds the zip, verifies the unzipped copy, and publishes the zip as a release.

## Sample pictures

The sample macaw (`pictures/macaw.jpg`) and the 800 sample photos (`photos/`) are AI-generated pictures.

## Copyright

© 2026 Tiny Moosh Games Inc. All rights reserved.

Tessera is not open source. No licence is granted to copy, modify or redistribute it.
