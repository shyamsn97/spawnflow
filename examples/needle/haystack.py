"""Needle in a massive haystack: 1M lines, root chunks and fans out parallel searchers.

Run:
    uv run python examples/needle/haystack.py
    uv run python examples/needle/haystack.py --num-lines 1000000
"""

from __future__ import annotations

import argparse
import random
import shutil
import string
import time
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth

TASK = (
    "A massive text file is at `{haystack_file}` ({num_lines:,} lines). Exactly one line matches "
    "`The magic number is <number>`. Find the 7-digit number.\n"
    "1. Run `spawnflow watch answer/` first, then split the line range into 4 chunks and spawn parallel "
    "`searcher` workers using:\n"
    '   `spawnflow spawn --profile searcher --name chunk_N "Search lines A..B of {haystack_file} for '
    '`The magic number is <number>`. If found, run `spawnflow put answer/found <7-digit-number>`, then `spawnflow done`."`\n'
    "2. After spawning all chunks, run `spawnflow idle` to sleep at 0 tokens while they run.\n"
    "3. When woken, check `spawnflow get answer/found`, verify it, run `spawnflow put answer/final <number>`, "
    "and run `spawnflow done`."
)


def generate_massive_context(num_lines: int = 1_000_000, *, seed: int = 7) -> tuple[str, str, int]:
    random.seed(seed)
    words = ["blah", "random", "text", "data", "content", "information", "sample"]
    answer = "".join(random.choices(string.digits, k=7))
    lines = [
        " ".join(random.choice(words) for _ in range(random.randint(3, 8)))
        for _ in range(num_lines)
    ]
    low = min(num_lines - 1, max(0, int(num_lines * 0.4)))
    high = min(num_lines - 1, max(low, int(num_lines * 0.6)))
    needle_line = random.randint(low, high)
    lines[needle_line] = f"The magic number is {answer}"
    print(f"Generated {num_lines:,} lines; magic number {answer} at line {needle_line}")
    return "\n".join(lines), answer, needle_line


def main() -> None:
    p = argparse.ArgumentParser(description="Needle in a 1M-line haystack")
    p.add_argument("--num-lines", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--worker-model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/needle-haystack")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    text, answer, _ = generate_massive_context(args.num_lines, seed=args.seed)
    haystack_file = out / "haystack.txt"
    haystack_file.write_text(text, encoding="utf-8")

    g = Graph.open(out / "graph")
    g.spawn(
        "lead",
        TASK.format(haystack_file=haystack_file, num_lines=args.num_lines),
        name="lead",
    )
    flow = Flow(
        profiles={
            "lead": AgentProfile(model=args.model),
            "searcher": AgentProfile(model=args.worker_model),
        },
        hooks=[Budget(seconds=180, usd=2.0), MaxDepth(1)],
        concurrency=8,
    )

    started = time.monotonic()
    flow.run(g)
    elapsed = time.monotonic() - started
    found = g.get("answer/final") or g.get("answer/found") or ""
    correct = answer in found
    print(f"\nResult: {found!r} | Expected: {answer} | Correct: {correct} | {elapsed:.1f}s")
    print("\n" + g.format_tree())
    if not correct:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
