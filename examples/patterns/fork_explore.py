"""Self-forking with shared context (`spawnflow spawn --fork`).

A `lead` agent inspects a slow Python module (`algo.py`) and benchmark (`bench.py`),
then self-forks twice with `spawnflow spawn --fork` so both child branches inherit
the lead's exact conversation context and workspace copy zero-copy. Each branch tries
a different optimization in its own isolated workdir, benchmarks it, and reports back.

Run:
    uv run python examples/patterns/fork_explore.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth

ALGO_PY = """\
def count_pairs_with_sum(nums: list[int], target: int) -> int:
    \"\"\"Return number of (i, j) pairs with i < j and nums[i] + nums[j] == target.\"\"\"
    total = 0
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                total += 1
    return total
"""

BENCH_PY = """\
import random, time
from algo import count_pairs_with_sum

# Correctness checks
assert count_pairs_with_sum([1, 5, 7, -1, 5], 6) == 3
assert count_pairs_with_sum([1, 1, 1, 1], 2) == 6
assert count_pairs_with_sum([], 0) == 0

rng = random.Random(42)
nums = [rng.randint(-500, 500) for _ in range(4000)]
t0 = time.perf_counter()
ans = count_pairs_with_sum(nums, 0)
ms = (time.perf_counter() - t0) * 1000
assert ans == 7930, f"expected 7930, got {ans}"
print(f"PASS {ms:.2f}ms")
"""

LEAD_TASK = """\
You are optimizing `algo.py` so `python3 bench.py` passes and runs as fast as possible.

Step 1 (this turn): Inspect `algo.py` and run `python3 bench.py` to record the baseline time.
Step 2 (next turn): Run `spawnflow watch score/` and fork yourself into TWO parallel branches using `spawnflow spawn --fork`
so both branches inherit your exact context and workspace copy:
  - `spawnflow spawn --fork --key hash_map --name hash_map "Optimize algo.py using a Counter/dict O(n) hash map, run python3 bench.py, record 'spawnflow put score/hash_map <ms>', then 'spawnflow done'."`
  - `spawnflow spawn --fork --key two_ptr --name two_ptr "Optimize algo.py using sort + two pointers, run python3 bench.py, record 'spawnflow put score/two_ptr <ms>', then 'spawnflow done'."`
After spawning both forks, run `spawnflow idle` to sleep at 0 tokens while they run.
Step 3 (when woken): Run `spawnflow list score/`. If only one score is posted so far, run `spawnflow idle` to wait for the second. Once both `score/hash_map` and `score/two_ptr` are posted, compare the two times, record the faster branch with `spawnflow put winner/best "<name>: <ms>"`, then run `spawnflow done`."""


def main() -> None:
    p = argparse.ArgumentParser(
        description="Self-forking with shared context (`spawnflow spawn --fork`)"
    )
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/fork-explore")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    work.mkdir(parents=True)
    (work / "algo.py").write_text(ALGO_PY, encoding="utf-8")
    (work / "bench.py").write_text(BENCH_PY, encoding="utf-8")

    g = Graph.open(out / "graph")
    g.spawn("coder", LEAD_TASK, name="lead", workdir=work)

    flow = Flow(
        profiles={"coder": AgentProfile(model=args.model)},
        hooks=[MaxDepth(1), Budget(seconds=120, turns=30)],
        concurrency=3,
    )
    flow.run(g)

    print("\nKV scores & winner:")
    for entry in g.list():
        print(f"  {entry['key']}: {entry['value']}")
    print("\n" + g.format_tree())


if __name__ == "__main__":
    main()
