"""Needle in a massive haystack: 1M lines, root chunks and fans out parallel searchers.

Matches the original `needle/haystack.py` setup (1,000,000 random-word lines with one
`The magic number is <7-digit-number>` planted between 40%-60%).

Run:
    uv run python examples/needle/haystack.py
    uv run python examples/needle/haystack.py --num-lines 1000000
"""

from __future__ import annotations

import argparse
import asyncio
import random
import shutil
import string
import time
from pathlib import Path

from rlmflow import Agent, Flow, Graph

TASK = (
    "A massive text file is at `{haystack_file}` ({num_lines:,} lines). Exactly one line matches "
    "`The magic number is <number>`. Find and return ONLY the 7-digit number.\n"
    "Split the line range into chunks and spawn parallel `searcher` workers with "
    "`rlm spawn --agent searcher --name chunk_N \"Search lines A..B of {haystack_file} ...\"`. "
    "Reply without calling bash to pause at 0 tokens until they finish, then `rlm get` their "
    "results and reply with the magic number."
)


def generate_massive_context(num_lines: int = 1_000_000, *, seed: int = 7) -> tuple[str, str, int]:
    random.seed(seed)
    words = ["blah", "random", "text", "data", "content", "information", "sample"]
    answer = "".join(random.choices(string.digits, k=7))
    lines = [" ".join(random.choice(words) for _ in range(random.randint(3, 8))) for _ in range(num_lines)]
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
    root = g.spawn(
        TASK.format(haystack_file=haystack_file, num_lines=args.num_lines),
        name="lead",
        agent="lead",
    )
    flow = Flow(
        agents={
            "lead": Agent(model=args.model, max_turns=15, max_depth=1),
            "searcher": Agent(model=args.worker_model, max_turns=10, max_depth=0),
        },
        concurrency=8,
    )

    started = time.monotonic()
    asyncio.run(flow.run(g))
    elapsed = time.monotonic() - started
    correct = answer in str(root.result)
    print(f"\nResult: {root.result!r} | Expected: {answer} | Correct: {correct} | {elapsed:.1f}s")
    print("\n" + g.format_tree())
    if not correct:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
