"""Decentralized peers: equal agents in one graph talking directly with `spawnflow send`.

There is no manager. `alice` (1), `bob` (2), and `carol` (3) each hold a private number.
`alice` asks `bob` and `carol` for their numbers via `spawnflow send`, sums all three (6),
writes `spawnflow put result/sum 6`, and sends the total back to them.

Run:
    uv run python examples/patterns/peers.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from spawnflow import AgentProfile, Budget, Flow, Graph

VALUES = {"alice": 1, "bob": 2, "carol": 3}

PROMPT = """\
You are {name}, one of three equal peers (alice, bob, carol) in one agent graph.
There is no manager. Your private number is {value}.

Use `spawnflow send <peer> "<message>"` to message another peer (e.g. `spawnflow send bob "What is your number?"`).
When waiting or finished, ALWAYS run `spawnflow idle` in bash.
- If you are `alice`: ask `bob` and `carol` for their private numbers, then run `spawnflow idle` until
  their replies arrive. Once you have both, compute the sum of all three numbers, run
  `spawnflow put result/sum <total>`, send the total back to `bob` and `carol`, and run `spawnflow idle`.
- If you are `bob` or `carol`: run `spawnflow idle` to wait for `alice`'s request, reply to her via
  `spawnflow send alice "..."` with your private number, then `spawnflow idle`."""


def main() -> None:
    p = argparse.ArgumentParser(description="Decentralized peers communicating via spawnflow send")
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--out-dir", default="examples/_runs/patterns/peers")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)

    g = Graph.open(out)
    for name, value in VALUES.items():
        g.spawn("peer", PROMPT.format(name=name, value=value), name=name)

    flow = Flow(
        profiles={"peer": AgentProfile(model=args.model)},
        hooks=[Budget(seconds=90, turns=20)],
        concurrency=3,
    )
    flow.run(g)
    print(f"Sum posted: {g.get('result/sum')!r}")
    print(g.format_tree())


if __name__ == "__main__":
    main()
