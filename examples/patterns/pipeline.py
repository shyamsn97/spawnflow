"""Pipeline pattern: sequential stages passing workspace artifacts through `Graph`."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth


def run_pipeline(topic: str, *, out_dir: Path, model: str = "gpt-5.4-mini") -> Graph:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    wd = out_dir / "workspace"
    wd.mkdir(parents=True, exist_ok=True)
    g = Graph.open(out_dir / "graph")

    flow = Flow(
        profiles={
            "researcher": AgentProfile(model=model),
            "writer": AgentProfile(model=model),
            "editor": AgentProfile(model=model),
        },
        hooks=[Budget(seconds=180, usd=2.0), MaxDepth(0)],
        concurrency=1,
    )

    g.spawn(
        "researcher",
        f"Research `{topic}` and write concise bullet notes to `notes.md`, then run `spawnflow done`.",
        name="research",
        workdir=wd,
    )
    flow.run(g)

    g.spawn(
        "writer",
        "Read `notes.md`, write a crisp 1-paragraph draft to `draft.md`, then run `spawnflow done`.",
        name="draft",
        workdir=wd,
    )
    flow.run(g)

    g.spawn(
        "editor",
        "Read `draft.md`, tighten the prose, write the final version to `final.md`, then run `spawnflow done`.",
        name="edit",
        workdir=wd,
    )
    flow.run(g)

    print(g.format_tree())
    if (wd / "final.md").exists():
        print("\n--- final.md ---\n" + (wd / "final.md").read_text(encoding="utf-8"))
    return g


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/pipeline")
    args = p.parse_args()
    run_pipeline(
        "content-addressed object stores",
        out_dir=Path(args.out_dir),
        model=args.model,
    )
