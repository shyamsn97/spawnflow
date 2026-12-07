"""Pipeline pattern: sequential stages passing workspace artifacts through `Graph`."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rlmflow import Agent, Budget, Flow, Graph


async def run_pipeline(topic: str, *, out_dir: Path, model: str = "gpt-5") -> Graph:
    g = Graph.open(out_dir)
    wd = out_dir / "workspace"
    flow = Flow(
        {
            "researcher": Agent(model=model, max_depth=0),
            "writer": Agent(model=model, max_depth=0),
            "editor": Agent(model=model, max_depth=0),
        },
        concurrency=1,
    )

    s1 = g.spawn(
        f"Research `{topic}` and write concise bullet notes to `notes.md`.",
        name="research",
        agent="researcher",
        workdir=wd,
    )
    flow.add_budget(Budget(root=s1, seconds=180))
    await flow.run(g)

    s2 = g.spawn(
        "Read `notes.md` and write a crisp draft to `draft.md`.",
        name="draft",
        agent="writer",
        workdir=wd,
    )
    flow.add_budget(Budget(root=s2, seconds=180))
    await flow.run(g)

    s3 = g.spawn(
        "Read `draft.md`, tighten the prose, and write the final version to `final.md`.",
        name="edit",
        agent="editor",
        workdir=wd,
    )
    flow.add_budget(Budget(root=s3, seconds=180))
    await flow.run(g)

    print(g.format_tree())
    return g


if __name__ == "__main__":
    asyncio.run(
        run_pipeline("content-addressed object stores", out_dir=Path("examples/_runs/pipeline"))
    )
