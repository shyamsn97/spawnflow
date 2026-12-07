"""Graph tour 04: `Graph.open(..., readonly=True)` and mutable `tag()` (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rlmflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "pop"
        g = Graph.open(run_dir)
        r = g.spawn("Evaluate v003", name="eval_v003", meta={"base": "v003"})
        r.tag(score=0.84, outcome="accepted")

        ro = Graph.open(run_dir, readonly=True)
        print("Read-only meta:", ro.run("eval_v003").meta)
        try:
            ro.run("eval_v003").tag(should_fail=True)
        except PermissionError as exc:
            print("Read-only guard worked:", exc)


if __name__ == "__main__":
    main()
