"""Graph tour 05: zero-replay `fork(at=sha, ...)` with workspace restore (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        w = g.spawn("worker", "Solve board", name="worker")
        (w.workdir / "board.txt").write_text("STATE_GOOD\n", encoding="utf-8")
        good = w.record("echo STATE_GOOD > board.txt", "ok")
        (w.workdir / "board.txt").write_text("STATE_JAMMED\n", encoding="utf-8")
        w.record("echo STATE_JAMMED > board.txt", "jammed")
        w.set_done()

        b = w.fork(at=good.sha, name="branch_0", task="Try another move.")
        print("Worker board:", w.read_file("board.txt").strip())
        print("Branch board:", (b.workdir / "board.txt").read_text(encoding="utf-8").strip())
        print(g.format_tree())


if __name__ == "__main__":
    main()
