#!/usr/bin/env python3
"""Launcher for the live PySide6 viscoelastic filament simulator."""

import sys
from pathlib import Path

# Ensure this file's directory (/Python) is on sys.path so that
# `from forward.forward_gui.app import main` works regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forward.forward_gui.app import main

if __name__ == "__main__":
    sys.exit(main())
