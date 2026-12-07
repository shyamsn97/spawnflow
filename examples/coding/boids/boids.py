"""Boids, built by three peer agents with no manager using atomic KV claims (`spawnflow put --if-absent`).

Run:
    uv run python examples/coding/boids/boids.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

BOIDS_DIR = Path(__file__).resolve().parent
if str(BOIDS_DIR) not in sys.path:
    sys.path.insert(0, str(BOIDS_DIR))

from validate import validate_project, write_report  # noqa: E402

from spawnflow import AgentProfile, Budget, Flow, Graph  # noqa: E402

PEERS = ("peer1", "peer2", "peer3")

SPEC = """\
Create a polished browser-based boids simulation in plain HTML, CSS, and
JavaScript, written into the current directory. Use no build tools or external
libraries. Render 2000 boids on a full-viewport 2D canvas, at 60fps. Use
spatial partitioning rather than all-pairs scanning, four species, small
orientation-aware shapes, and an on-canvas FPS readout.

Keep it calm and easy on the eyes: clear the canvas every frame, with no trails,
glow, additive blending or flashing. Use a soft dark background (a deep slate,
not pure black) and four muted, harmonious colors of similar brightness, so the
species read apart without any of them glaring. Motion should be smooth and
unhurried."""

TEAM = """\
You are {name}, one of three peers ({peers}) building this together in one
shared working directory. There is no manager: coordinate through the shared
KV (`spawnflow list`, `spawnflow get <key>`, `spawnflow put <key> [--if-absent] <val>`) and
direct peer messages (`spawnflow send <peer> "<msg>"` for bugs in another peer's file).

Protocol:
1. Run `spawnflow list` first (and again before deciding what to do next).
2. One peer plans: try `spawnflow put plan/spec --if-absent "<file breakdown & interfaces>"`.
   If it already exists, run `spawnflow get plan/spec` and claim an unclaimed file.
3. Before writing any file, claim it atomically:
     `spawnflow put claim/<filename> --if-absent {name}`
   Only edit files you claimed.
4. When a file is ready, record `spawnflow put done/<filename> "{name}: <1-line summary>"`.
5. Test the app in headless Chrome with:
     python3 {open_page} index.html
6. When every planned file is done and the app loads cleanly with no JS errors,
   run `spawnflow idle`.

{spec}"""


def main() -> None:
    p = argparse.ArgumentParser(description="Boids built by three peer agents with no manager")
    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument("--budget-seconds", type=float, default=300.0)
    p.add_argument("--out-dir", default="examples/_runs/coding/boids")
    args = p.parse_args()

    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    app_dir = out / "app"
    app_dir.mkdir(parents=True)

    g = Graph.open(out / "graph")
    for name in PEERS:
        others = ", ".join(peer for peer in PEERS if peer != name)
        g.spawn(
            "peer",
            TEAM.format(
                name=name,
                peers=others,
                open_page=BOIDS_DIR / "open_page.py",
                spec=SPEC,
            ),
            name=name,
            workdir=app_dir,
        )

    flow = Flow(
        profiles={"peer": AgentProfile(model=args.model)},
        hooks=[Budget(seconds=args.budget_seconds, turns=60)],
        concurrency=len(PEERS),
    )

    started = time.perf_counter()
    flow.run(g)
    elapsed = round(time.perf_counter() - started, 1)

    validation = validate_project(app_dir, browser=True, screenshot=out / "boids-smoke.png")
    write_report(validation, out / "validation.json")
    (out / "run-metadata.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "elapsed_seconds": elapsed,
                "usage": asdict(g.usage()),
                "validation_passed": validation["passed"],
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nKV entries ({len(g.list())}):")
    for entry in g.list():
        print(f"  [{entry.get('author')}] {entry['key']}: {str(entry['value'])[:80]}")
    print("\nvalidation:")
    for name, check in validation["checks"].items():
        print(f"  {'PASS' if check['passed'] else 'FAIL'} {name}: {str(check['detail'])[:200]}")
    print("\n" + g.format_tree())


if __name__ == "__main__":
    main()
