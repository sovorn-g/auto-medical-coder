"""Shared pytest config for the auto-medical-coder project.

Catalogue + index build can be slow (first-time embedding of ~70k codes). We allow generous
recursion/time and ensure a writable local data dir via the settings defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

# make ``src`` importable without an editable install when running tests directly
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for p in (str(_SRC), str(_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
