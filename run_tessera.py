"""Entry point for the packaged Tessera.exe (built by tools/build_windows.ps1).

With no arguments it opens the viewer on the sample macaw; otherwise it takes
the same commands as `python -m tessera` (check, mosaic, view, frames, ...).
"""

import sys

from tessera.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
