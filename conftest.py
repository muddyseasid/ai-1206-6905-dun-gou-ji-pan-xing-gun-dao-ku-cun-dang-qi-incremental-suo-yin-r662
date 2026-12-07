"""Pytest bootstrap for the src-layout project.

The documented unittest invocation uses ``PYTHONPATH=src``; this conftest makes
a plain ``pytest`` run from the repository root resolve the package the same
way, without requiring an editable install.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
