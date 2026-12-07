"""Graph tour 01: spawn runs, inspect usage & turns, and print the ASCII tree (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rlmflow import Graph, Usage


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        lead = g.spawn("Build a tiny calculator.", name="lead", agent="lead")
        lead.inject("Also support division.")
        child = g.spawn("Write tests.", name="tester", agent="worker", parent=lead)
        child.finish(
            "all 5 tests pass",
            usage=Usage(input_tokens=400, output_tokens=120, cost_usd=0.01),
        )
        lead.finish(
            "calculator ready",
            usage=Usage(input_tokens=800, output_tokens=200, cost_usd=0.02),
        )
        print("Total usage:", g.usage())
        print(g.format_tree())


if __name__ == "__main__":
    main()
