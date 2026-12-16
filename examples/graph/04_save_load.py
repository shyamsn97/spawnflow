"""Graph tour 04: `Graph.open(..., readonly=True)` and mutable `tag()` (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "pop"
        g = Graph.open(run_dir)
        r = g.spawn("eval", "Evaluate v003", name="eval_v003")
        r.tag(base="v003", score=0.84, outcome="accepted")

        ro = Graph.open(run_dir, readonly=True)
        print("Read-only meta:", ro.agent("eval_v003").meta)
        try:
            ro.agent("eval_v003").tag(should_fail=True)
        except PermissionError as exc:
            print("Read-only guard worked:", exc)


if __name__ == "__main__":
    main()
