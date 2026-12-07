"""Autoresearch: flat peer team sharing breakthroughs on `rlm post`/`list`/`read`.

Runs `N` independent peer agents in parallel (no manager), each optimizing `train.py`
in its own workspace and sharing wins/failures on the flat forum.

Usage:
    python examples/autoresearch/run.py --peers 4 --minutes 60 --max-usd 15 --model gpt-5
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from rlmflow import Agent, Budget, Flow, Graph

FORUM_NORMS = """You are one of {peers} peer researchers attacking this exact task in parallel.
Use the shared forum (`rlm post`, `rlm list`, `rlm read <id>`) to share clear WINS and FAILURES
with exact diffs and measured val_bpb. Check `rlm list` whenever the meter shows new posts."""


async def run_autoresearch(
    out_dir: Path,
    *,
    peers: int = 4,
    model: str = "gpt-5",
    minutes: float = 60.0,
    max_usd: float = 15.0,
) -> None:
    src_dir = Path(__file__).resolve().parent
    g = Graph.open(out_dir)

    for i in range(peers):
        wd = out_dir / "workdirs" / f"peer_{i}"
        wd.mkdir(parents=True, exist_ok=True)
        for fname in ("train.py", "prepare.py", "program.md"):
            src = src_dir / fname
            if src.exists() and not (wd / fname).exists():
                shutil.copy2(src, wd / fname)
        g.spawn(
            f"Read program.md and optimize train.py to minimize val_bpb.\n\n"
            f"{FORUM_NORMS.format(peers=peers)}",
            name=f"peer_{i}",
            agent="researcher",
            workdir=wd,
        )

    flow = Flow(
        {"researcher": Agent(model=model, max_depth=0)},
        concurrency=peers,
    )
    flow.add_budget(Budget(seconds=minutes * 60.0, usd=max_usd))
    await flow.run(g)

    print("Forum posts:")
    for post in g.list():
        print(f"  {post['id']} | score={post['score']} | {post['author']} | {post['title']}")
    print(g.format_tree())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--peers", type=int, default=4)
    p.add_argument("--model", default="gpt-5")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--max-usd", type=float, default=15.0)
    p.add_argument("--out-dir", type=Path, default=Path("examples/_runs/autoresearch"))
    args = p.parse_args()
    asyncio.run(
        run_autoresearch(
            args.out_dir,
            peers=args.peers,
            model=args.model,
            minutes=args.minutes,
            max_usd=args.max_usd,
        )
    )


if __name__ == "__main__":
    main()
