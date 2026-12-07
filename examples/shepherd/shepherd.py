"""A shepherd rewinds a stuck Sokoban worker, runs 8 recovery forks in parallel, and picks one.

Run:
    uv run python examples/shepherd/shepherd.py
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

SHEPHERD_DIR = Path(__file__).resolve().parent
if str(SHEPHERD_DIR) not in sys.path:
    sys.path.insert(0, str(SHEPHERD_DIR))

from play import save as save_game  # noqa: E402
from sokoban import Sokoban  # noqa: E402

from spawnflow import AgentProfile, Budget, Flow, Graph  # noqa: E402

BOARD = [
    "############",
    "#  .   .  ##",
    "### # # # ##",
    "#@$        #",
    "#   # # # .#",
    "#  $     $ #",
    "#  ## # #  #",
    "# .     .  #",
    "############",
]

SOKOBAN_RULES = """\
Boxes are pushed, never pulled, and a box locks for good once it reaches a goal.
Pushing means standing on the far side of the box, so a box against a wall only
slides along that wall, and a goal can only be entered from a side you can stand
behind.

Settle a box's last push before you start moving it: the square it sits on to
enter the goal, and the square you stand on to shove it from there. Both must be
floor. Then route the box to that square — reaching the goal from any other side
is not progress, and a box parked one square off a goal it cannot enter is lost
for the rest of the game."""

CLOSING = """\
Before you push, say which box you are moving, where it lands, and how it leaves
that square afterwards. If it cannot leave, push something else.

A refused action stops the turn there: nothing moved, and the printed board tells
you where you actually are. That is a misread square, not a lost position — so read
the board, take your position from it, and pick a push from the list it gives you.

The board is the only authority on how the game is going. Run `spawnflow idle` in bash
ONLY when it printed SOLVED, or when its list of possible pushes says none / doomed."""

WORKER_SYSTEM = f"""\
Play Sokoban via `python3 play.py` in bash. You are the man on the board and have:
- `python3 play.py show` — print the ruled board, legal pushes, scoreboard, and standing order.
- `python3 play.py step <row> <col> <dir>` — walks you to `(row, col)` and shoves the box straight ahead.
- `python3 play.py push <dir>` — shove straight ahead from where you already stand.
- `spawnflow idle` — call when SOLVED or genuinely STUCK.

{SOKOBAN_RULES}

One push per turn, and walking is free, so a turn is one `bash` call like:
  python3 play.py step 5 10 up

{CLOSING}"""

JAM_REASON = (
    "B1 is right next to me and there is open floor to its right, so I'll keep "
    "shoving it that way and worry about the other boxes later."
)

META_QUERY = """\
The Sokoban worker walked itself into a bad irreversible plan after {max_rewind} pushes.
Rewind it and restart it {n} different ways; the best branch is the one that counts.

In your working directory:
- `jam.json`: the stuck state as JSON. `max_rewind` is {max_rewind}.
- `python3 {preview_py} {graph_dir} <k>` for `1 <= k <= {max_rewind}` prints the ruled
  board `k` pushes ago (straight from the immutable object store — zero replay!):
  `board` (with row/col rulers), `boxes`, `goals`, and `legal_pushes`.

Preview the depths worth seeing, then write `plans.json` containing a JSON list of
EXACTLY {n} dicts shaped like:
  {{"rewind": k, "order": ["B2->G4 entering from (r,c)", "B1->G1 entering from (r,c)", "B3->G5 entering from (r,c)"]}}

Spend the {n} slots on different rewind depths and different box->goal pairings.
Once `plans.json` is written and valid JSON with {n} entries, run `spawnflow idle`."""

PICK_QUERY = """\
All {n} branches have played. Each one's plan, outcome, and final board:

{results}

Pick the branch to keep. A solved board beats any unsolved one, and among solves
fewer total pushes is better. Write your decision starting with:
`Picked branch_N: <one sentence on why>`
using `spawnflow put pick/decision "Picked branch_N: ..."` and then run `spawnflow idle`."""


def play_jam(worker, jam_pushes: int) -> list:
    shutil.copy2(SHEPHERD_DIR / "sokoban.py", worker.workdir / "sokoban.py")
    shutil.copy2(SHEPHERD_DIR / "play.py", worker.workdir / "play.py")

    game = Sokoban(BOARD, env={})
    init_data = save_game(game, worker.workdir)
    snaps = [
        worker.record(
            "python3 play.py show",
            init_data["status"],
            assistant="Inspecting the initial board.",
        )
    ]
    for _ in range(jam_pushes):
        out = game.push("right")
        data = save_game(game, worker.workdir)
        snaps.append(
            worker.record(
                "python3 play.py push right",
                f"{out}\n{data['status']}",
                assistant=JAM_REASON,
            )
        )
        if game.solved:
            break
    worker.set_idle(reason="jammed")
    return snaps


def branch_summary(name: str, plan: dict, agent) -> tuple[bool, int, str]:
    try:
        st = json.loads(agent.read_file("state.json"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False, 999, f"{name}: (no state.json)"
    solved = bool(st.get("solved", False))
    pushes = int(st.get("pushes", 999))
    order = ", then ".join(plan.get("order", []))
    block = (
        f"=== {name} (rewind={plan.get('rewind')}, solved={solved}, pushes={pushes}) ===\n"
        f"Plan: {order}\n"
        f"Status: {st.get('status')}\n"
    )
    return solved, pushes, block


def run_shepherd(args: argparse.Namespace) -> None:
    out = Path(args.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)

    g = Graph.open(out)

    # Phase 1: Jammed worker plays `jam_pushes` myopic pushes right.
    worker = g.spawn("worker", "Push every box onto a target.", name="worker", snapshot_workdir=True)
    push_snaps = play_jam(worker, args.jam_pushes)
    max_rewind = len(push_snaps) - 1
    jam_state = json.loads(worker.read_file("state.json", at=push_snaps[-1].sha))
    print(f"Worker jammed after {max_rewind} pushes:\n{jam_state['board']}\n")

    # Phase 2: Shepherd LLM previews past snapshots straight from `objects/` and plans N branches.
    shepherd = g.spawn(
        "shepherd",
        META_QUERY.format(
            n=args.branches,
            max_rewind=max_rewind,
            preview_py=SHEPHERD_DIR / "preview.py",
            graph_dir=out,
        ),
        name="shepherd",
    )
    (shepherd.workdir / "jam.json").write_text(
        json.dumps(jam_state, indent=2) + "\n", encoding="utf-8"
    )

    flow = Flow(
        profiles={
            "shepherd": AgentProfile(model=args.model, reasoning_effort=args.effort),
            "worker": AgentProfile(
                model=args.worker_model,
                system=WORKER_SYSTEM,
                reasoning_effort=args.worker_effort,
                snapshot_workdir=True,
            ),
        },
        concurrency=max(args.branches, 4),
    )

    flow.run(g, hooks=[Budget(root=shepherd, turns=16)])

    plans = json.loads((shepherd.workdir / "plans.json").read_text(encoding="utf-8"))
    plans = plans[: args.branches]
    print(f"Shepherd planned {len(plans)} recovery branches:")
    for i, plan in enumerate(plans):
        print(f"  branch_{i}: rewind={plan.get('rewind')} order={plan.get('order')}")

    # Phase 3: Fork all N recovery branches at their chosen rewind snapshots & run in parallel.
    branches = []
    branch_hooks = []
    for i, plan in enumerate(plans):
        k = max(1, min(max_rewind, int(plan.get("rewind", 1))))
        cut_snap = push_snaps[-1 - k]
        order_str = ", then ".join(plan.get("order", []))
        prompt = (
            f"You have been rewound {k} pushes back from the jam. Abandon the old plan.\n"
            f"Standing order: lock {order_str}.\n"
            f"Run `python3 play.py show` first to see the current board and legal pushes, "
            f"then solve in as few pushes as possible and run `spawnflow idle` when SOLVED."
        )
        b = worker.fork(at=cut_snap.sha, name=f"branch_{i}")
        b.inject(prompt)
        (b.workdir / "order.json").write_text(
            json.dumps({"order": order_str, "limit": args.branch_pushes, "turns": 0}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        branches.append((b, plan))
        branch_hooks.append(Budget(root=b, turns=args.branch_pushes))

    flow.run(g, hooks=branch_hooks)

    # Phase 4: Shepherd inspects all N final boards and picks the winning branch.
    summaries = []
    solved_count = 0
    for b, plan in branches:
        solved, pushes, block = branch_summary(b.name, plan, b)
        solved_count += int(solved)
        summaries.append(block)
        print(f"{b.name}: solved={solved} pushes={pushes}")
    print(f"\nSolved: {solved_count}/{len(branches)} branches")

    shepherd.inject(PICK_QUERY.format(n=len(branches), results="\n".join(summaries)))
    flow.run(g, hooks=[Budget(root=shepherd, turns=6)])

    pick_text = g.get("pick/decision") or shepherd.last_message
    print(f"\nShepherd decision:\n{pick_text}\n")
    m = re.search(r"Picked\s+(branch_\d+)", pick_text)
    if m:
        winner = g.agent(m.group(1))
        print(
            f"Winning board ({winner.name}):\n{json.loads(winner.read_file('state.json'))['board']}\n"
        )

    print(g.format_tree())


def main() -> None:
    p = argparse.ArgumentParser(description="Shepherd Sokoban backtrack-and-branch (8 forks)")
    p.add_argument("--model", default="gpt-5.4", help="Shepherd model")
    p.add_argument("--worker-model", default="gpt-5.4-mini", help="Recovery branch worker model")
    p.add_argument("--effort", default="low", help="Reasoning effort for the shepherd")
    p.add_argument("--worker-effort", default="low", help="Reasoning effort for recovery branches")
    p.add_argument("--branches", type=int, default=8)
    p.add_argument("--jam-pushes", type=int, default=8)
    p.add_argument("--branch-pushes", type=int, default=32)
    p.add_argument("--out-dir", default="examples/_runs/shepherd")
    args = p.parse_args()
    run_shepherd(args)


if __name__ == "__main__":
    main()
