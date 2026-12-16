"""Graph tour 03: non-destructive context edits (`replace`, `drop`) (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        r = g.spawn("coder", "Initial task", name="coder")
        r.inject("Noisy 20KB log output...")
        r.inject("Useful finding: bug is on line 42.")

        print("Before edit:", [m.text for m in r.messages()])
        r.replace(1, "[summary: ran tests, saw failure on line 42]")
        print("After replace:", [m.text for m in r.messages()])

        r.drop(1)
        print("After drop:", [m.text for m in r.messages()])
        print("Full commit ops:", [n.op for n in r.nodes])


if __name__ == "__main__":
    main()
