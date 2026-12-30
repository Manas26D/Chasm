"""Logging setup. Log messages describe operations and identifiers only, never record contents."""

from __future__ import annotations

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if getattr(root, "_chasm_configured", False):
        root.setLevel(level.upper())
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Third-party libraries are noisy at INFO.
    for noisy in ("matplotlib", "PIL", "httpx", "httpcore", "numba", "sdv", "rdt", "copulas", "ctgan"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._chasm_configured = True  # type: ignore[attr-defined]
