"""Lossless automatic context compaction (`Compact` hook).

An agent inspects 5 files across separate turns while `Compact(max_tokens=None, max_messages=6,
keep_head=1, keep_recent=2)` automatically summarizes older turns via `flow.llm_query`.
Even after compaction drops earlier raw turns from the active context window, the agent
retains the summarized numbers to compute the exact total — and the full uncompacted
history remains preserved in `agent.history`.

Run:
    uv run python examples/patterns/compact_long.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Compact, Flow, Graph

CLUES = {
    "part_1.txt": 113,
    "part_2.txt": 227,
    "part_3.txt": 349,
    "part_4.txt": 461,
    "part_5.txt": 587,
}

TASK = """\
There are 5 files (`part_1.txt` .. `part_5.txt`) in this directory, each containing one integer.
Read ONLY ONE file per turn (start with `part_1.txt`, then `part_2.txt`, ..., up to `part_5.txt`).
Do NOT read multiple files in the same bash command.
After reading `part_5.txt`, sum all 5 integers, run `spawnflow put answer/total <sum>`, and run `spawnflow idle`."""


def main() -> None:
    p = argparse.ArgumentParser(description="Lossless context compaction via the Compact hook")
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/compact-long")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    work.mkdir(parents=True)
    for fname, val in CLUES.items():
        (work / fname).write_text(f"value = {val}\n", encoding="utf-8")

    expected = sum(CLUES.values())
    g = Graph.open(out / "graph")
    root = g.spawn("worker", TASK, name="root", workdir=work)

    flow = Flow(
        profiles={"worker": AgentProfile(model=args.model)},
        hooks=[
            Compact(max_tokens=None, max_messages=6, keep_head=1, keep_recent=2),
            Budget(seconds=120, turns=20),
        ],
    )
    flow.run(g)

    compactions = [e for e in g.events() if e.kind == "edit" and e.data.get("op") == "compact"]
    got = g.get("answer/total")
    print(f"Expected total : {expected}")
    print(f"Agent answer   : {got!r}")
    print(f"Compactions    : {len(compactions)}")
    print(
        f"Active msgs    : {len(root.messages())} (total snapshots in history: {len(root.history)})"
    )
    print(f"Usage (incl. compaction): {g.usage()}")
    print("\n" + g.format_tree())


if __name__ == "__main__":
    main()
