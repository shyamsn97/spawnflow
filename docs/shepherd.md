# Shepherd Walkthrough

[`examples/shepherd/shepherd.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/shepherd/shepherd.py) demonstrates **zero-copy branching** (`agent.fork(at=sha)`) on a Sokoban puzzle.

<p align="center">
  <img src="static/graphs/shepherd.gif" alt="Eight forks branch from an earlier snapshot" width="600" />
</p>

## How it works

1. A `root` agent inspects the puzzle and writes its initial state, producing a snapshot `sha` with a recorded workspace (`tree_sha`).
1. Host code calls `root.fork(at=sha, name=f"branch_{i}", workdir=branch_dir)` to create 8 parallel branches.
   - Each branch shares the exact same content-addressed message SHAs (zero copy, zero context replay).
   - Each branch gets its own restored `workdir` and empty `watches=[]`.
1. Each branch receives a distinct steering hint via `branch.inject(...)` and runs in parallel under `Flow`.
1. [`examples/shepherd/preview.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/shepherd/preview.py) reads the resulting `Graph` read-only (`Graph.open(..., readonly=True)`) and renders the branch states directly from snapshots with **zero replay**.

Run it:

```bash
uv run python examples/shepherd/shepherd.py --branches 8
```
