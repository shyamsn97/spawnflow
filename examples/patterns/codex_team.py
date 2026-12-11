"""Codex lead orchestrating parallel `spawnflow` workers via `CodexHarness`.

Demonstrates mixing `CodexHarness` (as the lead) with fast built-in `gpt-5.4-mini`
workers (or `--codex-workers` for all-Codex agents) in a single `Flow`.

Run:
    uv run python examples/patterns/codex_team.py
    uv run python examples/patterns/codex_team.py --codex-workers
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, CodexHarness, Flow, Graph, LiveTree, MaxDepth

FILES = {
    "service_a.py": "def add(a, b):\n    return a - b  # BUG: wrong operator\n",
    "service_b.py": "def is_even(n):\n    return n % 2 == 1  # BUG: inverted check\n",
}

LEAD_TASK = """\
There are two tiny Python files (`service_a.py`, `service_b.py`) in this directory, each with a bug.
1. Spawn two parallel `worker` agents using `spawnflow spawn`:
   - `spawnflow spawn --profile worker --key fix_a --name fix_a "Fix the bug in service_a.py, verify with python3 -c 'import service_a; assert service_a.add(2,3)==5', post 'spawnflow put done/a fixed', then 'spawnflow idle'."`
   - `spawnflow spawn --profile worker --key fix_b --name fix_b "Fix the bug in service_b.py, verify with python3 -c 'import service_b; assert service_b.is_even(4)', post 'spawnflow put done/b fixed', then 'spawnflow idle'."`
2. End your turn so spawnflow wakes you once both workers finish.
3. When woken, check `spawnflow list done/`, verify both files with python3, and post `spawnflow put summary/all verified`."""


def main() -> None:
    p = argparse.ArgumentParser(description="Codex lead orchestrating parallel spawnflow workers")
    p.add_argument("--worker-model", default="gpt-5.4-mini")
    p.add_argument("--codex-model", default=None)
    p.add_argument("--codex-workers", action="store_true", help="Use CodexHarness for workers too")
    p.add_argument("--out-dir", default="examples/_runs/patterns/codex-team")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    work.mkdir(parents=True)
    for fname, content in FILES.items():
        (work / fname).write_text(content, encoding="utf-8")

    g = Graph.open(out / "graph")
    g.spawn("lead", LEAD_TASK, name="lead", workdir=work)

    worker_profile = (
        AgentProfile(harness=CodexHarness(model=args.codex_model))
        if args.codex_workers
        else AgentProfile(model=args.worker_model)
    )
    flow = Flow(
        profiles={
            "lead": AgentProfile(harness=CodexHarness(model=args.codex_model)),
            "worker": worker_profile,
        },
        hooks=[MaxDepth(1), Budget(seconds=300, usd=2.0)],
        concurrency=3,
    )

    flow.run(g, consumers=[LiveTree()])
    print("\nKV entries:")
    for entry in g.list():
        print(f"  {entry['key']}: {entry['value']}")
    print("\n" + g.format_tree())


if __name__ == "__main__":
    main()
