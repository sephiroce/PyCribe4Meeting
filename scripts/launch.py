"""Start the app from its own isolated interpreter."""
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    # Tcl/Tk must use this runtime's bundled libraries.
    os.environ.pop("TCL_LIBRARY", None)
    os.environ.pop("TK_LIBRARY", None)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.__main__ import main

    raise SystemExit(main())
