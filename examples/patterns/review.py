"""Review loop: a root critiques an IDLE writer twice, waking it with `spawnflow send`.

Run:
    uv run python examples/patterns/review.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth

TASK = """\
1. Launch a writer agent:
   `spawnflow spawn --profile writer --name writer "Write a four-line poem about a lighthouse to poem.txt, then run 'spawnflow send reviewer draft_ready' and 'spawnflow idle'."`
2. Run `spawnflow idle` to sleep until the writer messages you.
3. Read `poem.txt`, then send the writer a concrete critique using `spawnflow send writer "<critique> — revise poem.txt, then run 'spawnflow send reviewer revised' and 'spawnflow idle'."`
   (which wakes the writer to revise `poem.txt`), then run `spawnflow idle` until it replies.
4. Do this critique-and-revise cycle TWICE, then run `spawnflow put poem/final "$(cat poem.txt)"` and `spawnflow done`."""


def main() -> None:
    p = argparse.ArgumentParser(description="Review loop: root critiques and wakes writer twice")
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/review")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)

    g = Graph.open(out)
    wd = out / "workspace"
    g.spawn("reviewer", TASK, name="reviewer", workdir=wd)
    flow = Flow(
        profiles={
            "reviewer": AgentProfile(model=args.model),
            "writer": AgentProfile(model=args.model),
        },
        hooks=[MaxDepth(1), Budget(seconds=120, turns=20)],
        concurrency=2,
    )
    flow.run(g)
    poem = g.get("poem/final") or ((wd / "poem.txt").read_text() if (wd / "poem.txt").exists() else "")
    print(f"\nFinal poem:\n{poem}\n")
    print(g.format_tree())


if __name__ == "__main__":
    main()
