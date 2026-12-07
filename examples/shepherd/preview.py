"""Zero-replay board preview CLI: reads `worker`'s past `state.json` directly from `objects/`."""

from __future__ import annotations

import json
import sys

from spawnflow import Graph


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: preview.py <graph_dir> <k>")
    graph_dir, k = sys.argv[1], int(sys.argv[2])
    g = Graph.open(graph_dir, readonly=True)
    worker = g.agent("worker")
    push_snaps = [s for s in worker.history if s.op == "step"]
    max_rewind = len(push_snaps) - 1
    if not (1 <= k <= max_rewind):
        raise SystemExit(f"k must be in 1..{max_rewind}, got {k}")
    snap = push_snaps[-1 - k]
    st = json.loads(worker.read_file("state.json", at=snap.sha))
    print(f"=== k={k} pushes ago (pushes={st['pushes']}) ===")
    print(st["board"])
    print("boxes:", st["boxes"])
    print("goals:", st["goals"])
    print("legal_pushes:", st["legal_pushes"])


if __name__ == "__main__":
    main()
