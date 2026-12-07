"""Task board pattern: N peers atomically claim tasks using `spawnflow put --if-absent`."""

from __future__ import annotations

import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph


def run_board(
    tasks: list[str], *, out_dir: Path, workers: int = 3, model: str = "gpt-5.4-mini"
) -> Graph:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    g = Graph.open(out_dir)
    for i, t in enumerate(tasks):
        g.put(f"todo/t{i}", t)

    for i in range(workers):
        g.spawn(
            "worker",
            "Check `spawnflow list todo/` and `spawnflow list claim/`.\n"
            "Claim an unclaimed task atomically with `spawnflow put claim/tK --if-absent worker_i`.\n"
            "If the claim fails (already claimed), pick another unclaimed task.\n"
            "Write your solution to `spawnflow put done/tK '<solution>'`, then check if any unclaimed "
            "tasks remain. When all tasks are claimed/done, run `spawnflow idle`.",
            name=f"worker_{i}",
        )

    flow = Flow(
        profiles={"worker": AgentProfile(model=model)},
        hooks=[Budget(seconds=120, turns=30)],
        concurrency=workers,
    )
    flow.run(g)
    print(g.format_tree())
    return g


if __name__ == "__main__":
    run_board(
        [
            "Write a 10-line Python prime sieve",
            "Write a 10-line Python JSON flattener",
            "Write a 10-line Python topological sort",
        ],
        out_dir=Path("examples/_runs/board"),
    )
