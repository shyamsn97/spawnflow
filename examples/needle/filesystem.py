"""Needle in a haystack across many files: root splits into batches for parallel `searcher`s.

Run:
    uv run python examples/needle/filesystem.py
    uv run python examples/needle/filesystem.py --num-files 100 --seed 7
"""

from __future__ import annotations

import argparse
import random
import shutil
import string
import time
from pathlib import Path

from spawnflow import AgentProfile, Budget, ClaudeCodeHarness, Flow, Graph, MaxDepth

TASK = (
    "There are {n} text files (`file_0000.txt` .. `file_{last:04d}.txt`) in `{haystack_dir}`. "
    "Exactly one line in one file matches `The magic number is <number>`.\n"
    "1. Run `spawnflow watch answer/` first, then split the filenames into batches and spawn parallel `searcher` agents using:\n"
    '   `spawnflow spawn --profile searcher --key batch_N --name batch_N "Search file_0000.txt..file_0009.txt '
    'in {haystack_dir} for `The magic number is <number>`. If found, run `spawnflow put answer/found <7-digit-number>`, then `spawnflow done`."`\n'
    "2. After spawning all batches, run `spawnflow idle` to sleep at 0 tokens while searchers run.\n"
    "3. When woken, check `spawnflow list answer/` and `spawnflow get answer/found`. Once you have verified the "
    "7-digit number, run `spawnflow put answer/final <number>` and `spawnflow done`."
)


def generate_haystack(directory: Path, num_files: int = 100, lines_per_file: int = 200) -> str:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    answer = "".join(random.choices(string.digits, k=7))
    needle_file = random.randint(0, num_files - 1)
    needle_line = random.randint(0, lines_per_file - 1)

    for i in range(num_files):
        lines = []
        for j in range(lines_per_file):
            if i == needle_file and j == needle_line:
                lines.append(f"The magic number is {answer}")
            else:
                n = random.randint(3, 8)
                lines.append(" ".join(random.choice(words) for _ in range(n)))
        (directory / f"file_{i:04d}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"Needle in file_{needle_file:04d}.txt line {needle_line} (answer={answer})")
    return answer


def main() -> None:
    p = argparse.ArgumentParser(description="Needle in a haystack across many files")
    p.add_argument("--num-files", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--worker-model", default="gpt-5.4-mini")
    p.add_argument("--harness", choices=["bash", "claude"], default="bash")
    p.add_argument("--out-dir", default="examples/_runs/needle-filesystem")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    haystack_dir = out / "haystack"
    haystack_dir.mkdir(parents=True)

    random.seed(args.seed)
    answer = generate_haystack(haystack_dir, num_files=args.num_files)

    g = Graph.open(out / "graph")
    g.spawn(
        "lead",
        TASK.format(n=args.num_files, last=args.num_files - 1, haystack_dir=haystack_dir),
        name="lead",
        workdir=haystack_dir,
    )

    def _prof(model: str) -> AgentProfile:
        if args.harness == "claude":
            return AgentProfile(
                harness=ClaudeCodeHarness(model=model, max_budget_usd=0.25, timeout=180.0)
            )
        return AgentProfile(model=model)

    flow = Flow(
        profiles={
            "lead": _prof(args.model),
            "searcher": _prof(args.worker_model),
        },
        hooks=[MaxDepth(1), Budget(seconds=180)],
        concurrency=10,
    )

    started = time.monotonic()
    flow.run(g)
    elapsed = time.monotonic() - started
    found = g.get("answer/final") or g.get("answer/found") or g.agent("lead").last_message
    correct = answer in str(found)

    print(f"\nResult: {found!r} | Expected: {answer} | Correct: {correct} | {elapsed:.1f}s")
    print("\n" + g.format_tree())
    if not correct:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
