"""Standalone headless-Chrome screenshot CLI wrapping `examples/coding/boids/browser.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from browser import look


def main() -> None:
    rel = sys.argv[1] if len(sys.argv) > 1 else "index.html"
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    target = Path(rel).resolve()
    console, shots = look(target, target.parent / ".screenshots", seconds=min(seconds, 10.0), screenshots=2)
    print(json.dumps({"console": console, "screenshots": [str(s) for s in shots]}, indent=2))


if __name__ == "__main__":
    main()
