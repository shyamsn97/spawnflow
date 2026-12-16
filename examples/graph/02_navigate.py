"""Graph tour 02: navigate nodes, children, subtree, and historical files (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        r = g.spawn("coder", "Edit app.py", name="coder")
        (r.workdir / "app.py").write_text("x = 1\n", encoding="utf-8")
        n1 = r.record("echo 'x = 1' > app.py", "ok")
        (r.workdir / "app.py").write_text("x = 2\n", encoding="utf-8")
        n2 = r.record("echo 'x = 2' > app.py", "ok")

        print("Step 1 app.py:", r.read_file("app.py", at=n1.sha).strip())
        print("Step 2 app.py:", r.read_file("app.py", at=n2.sha).strip())
        print("Subtree:", [x.name for x in r.subtree()])


if __name__ == "__main__":
    main()
