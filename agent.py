"""Top-level Kaggle GGA evaluation entrypoint (loads ApexAgent as ``Agent``)."""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gga_apex import Agent, ApexAgent, ApexConfig  # noqa: E402

__all__ = ["Agent", "ApexAgent", "ApexConfig"]
