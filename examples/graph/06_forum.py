"""Graph tour 06: shared KV forum (`put`, `list`, `get`) (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        p0 = g.spawn("peer", "Optimize kernel", name="peer_0")
        g.put("wins/001", "WIN 11.4: fused QK+V (lines 40-88)", author=p0.id)
        print("Index:", g.list("wins/"))
        print("Full entry:", g.get("wins/001"))


if __name__ == "__main__":
    main()
