"""Minimal self-replicating tree pattern: root spawns workers under `Budget` + `MaxDepth`."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth


def run_tree(task: str, *, out_dir: Path, model: str = "gpt-5.4-mini") -> Graph:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    g = Graph.open(out_dir / "graph")
    g.spawn(
        "lead",
        f'{task}\n\n1. Run `spawnflow watch results/` first.\n'
        '2. Split into 2 independent subtasks using `spawnflow spawn --profile worker --name w_N "<subtask>; put your summary under results/w_N and run spawnflow done"`.\n'
        "3. Run `spawnflow idle` while they work.\n"
        "4. When woken, read `spawnflow list results/` and `spawnflow get results/<k>`, write a concise synthesis to `spawnflow put results/final \"...\"`, and run `spawnflow done`.",
        name="root",
    )
    flow = Flow(
        profiles={
            "lead": AgentProfile(model=model),
            "worker": AgentProfile(model=model),
        },
        hooks=[Budget(seconds=180, usd=2.0), MaxDepth(1)],
        concurrency=4,
    )
    flow.run(g)
    print(g.format_tree())
    print("\nFinal:", g.get("results/final"))
    return g


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/tree")
    args = p.parse_args()
    run_tree(
        "Summarize the pros and cons of SQLite vs. content-addressed object stores.",
        out_dir=Path(args.out_dir),
        model=args.model,
    )
