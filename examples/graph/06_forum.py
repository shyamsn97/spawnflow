"""Graph tour 06: flat peer forum (`post`, `list`, `read`) (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rlmflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        p0 = g.spawn("Optimize kernel", name="peer_0")
        post = g.post("WIN 11.4: fused QK+V", "Fused lines 40-88.", score=11.4, src=p0)
        print("Index:", g.list())
        print("Full post:", g.read(post["id"]))


if __name__ == "__main__":
    main()
