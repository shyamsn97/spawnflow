"""Graph tour 01: spawn agents, inspect usage & nodes, and print the ASCII tree (offline)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from spawnflow import Graph, Usage


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        g = Graph.open(Path(tmp) / "run")
        lead = g.spawn("lead", "Build a tiny calculator.", name="lead")
        lead.inject("Also support division.")
        child = g.spawn("worker", "Write tests.", name="tester", parent=lead)
        child.record("pytest", "all 5 tests pass")
        g.add_usage(Usage(input_tokens=400, output_tokens=120, cost_usd=0.01))
        child.set_done()
        lead.record("echo ready", "calculator ready")
        g.add_usage(Usage(input_tokens=800, output_tokens=200, cost_usd=0.02))
        lead.set_done()
        print("Total usage:", g.usage())
        print(g.format_tree())


if __name__ == "__main__":
    main()
