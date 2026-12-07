"""Graph tour 05: zero-replay `fork(at=k, ...)` with workspace restore (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rlmflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        w = g.spawn("Solve board", name="worker")
        (w.workdir / "board.txt").write_text("STATE_GOOD\n", encoding="utf-8")
        w.record("echo STATE_GOOD > board.txt", "ok")
        (w.workdir / "board.txt").write_text("STATE_JAMMED\n", encoding="utf-8")
        w.finish("jammed")

        b = w.fork(at=1, name="branch_0", prompt="Try another move.")
        print("Worker board:", w.read("board.txt").strip())
        print("Branch board:", (b.workdir / "board.txt").read_text(encoding="utf-8").strip())
        print(g.format_tree())


if __name__ == "__main__":
    main()
