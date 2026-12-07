"""Graph tour 03: frozen context edits (`drop`, `replace`, `revert_to_last_good`) (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rlmflow import Graph


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        r = g.spawn("Initial task", name="coder")
        r.inject("Noisy 20KB log output...")
        r.inject("Useful finding: bug is on line 42.")
        r.mark_last_good()

        print("Before drop:", [m.text for m in r.messages()])
        noisy_sha = r.messages()[1].sha
        r.replace(noisy_sha, text="[summary: ran tests, saw failure on line 42]")
        print("After replace:", [m.text for m in r.messages()])

        r.revert_to_last_good()
        print("After revert:", [m.text for m in r.messages()])
        print("Full commit ops:", [c.op for c in r.turns])


if __name__ == "__main__":
    main()
