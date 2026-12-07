"""Minimal self-replicating tree pattern: root spawns workers under a subtree `Budget`."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rlmflow import Agent, Budget, Flow, Graph


async def run_tree(task: str, *, out_dir: Path, model: str = "gpt-5") -> Graph:
    g = Graph.open(out_dir)
    root = g.spawn(
        f'{task}\n\nSplit independent subtasks using `rlm spawn --agent worker "..."`, '
        "reply without calling bash to pause while they run, then collect with `rlm get <id>`.",
        name="root",
        agent="lead",
    )
    flow = Flow(
        {
            "lead": Agent(model=model, max_depth=1),
            "worker": Agent(model=model, max_depth=0),
        },
        concurrency=6,
    )
    flow.add_budget(Budget(root=root, seconds=300, usd=5.0))
    await flow.run(g)
    return g


if __name__ == "__main__":
    asyncio.run(
        run_tree(
            "Summarize the pros and cons of SQLite vs. content-addressed object stores.",
            out_dir=Path("examples/_runs/tree"),
        )
    )
