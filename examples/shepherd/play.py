"""Standalone Sokoban CLI used by workers inside `examples/shepherd/shepherd.py`."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

from sokoban import IllegalAction, Sokoban

PKL = Path("game.pkl")
STATE = Path("state.json")
ORDER = Path("order.json")


def snapshot(game: Sokoban) -> dict:
    env = game.env
    return {
        "board": game.grid(),
        "render": game.render(ids=True),
        "status": game.status(),
        "boxes": {k: list(v) for k, v in game.box_items()},
        "goals": {k: list(v) for k, v in game.goal_items()},
        "legal_pushes": game.legal_pushes(),
        "pushes_here": game.pushes_here(),
        "solved": game.solved,
        "pushes": int(env.get("pushes", 0)),
        "placed": int(env.get("placed", 0)),
        "box_count": int(env.get("box_count", 0)),
        "dist": game.dist,
        "doomed": game.doomed(),
    }


def save(game: Sokoban, directory: Path = Path(".")) -> dict:
    (directory / PKL).write_bytes(pickle.dumps(game))
    data = snapshot(game)
    (directory / STATE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def _scoreboard(st: dict, turns_used: int, limit: int | None) -> str:
    dist = st["dist"]
    remaining = f"~{max(0, limit - turns_used)} turns left" if limit is not None else "no turn cap"
    return (
        f"Standing: {st['pushes']} pushes, "
        f"{st['placed']}/{st['box_count']} boxes locked, "
        f"{dist} to go, {remaining}.\n"
        "Only the best of several parallel attempts is kept: solving scores 1000 "
        f"minus total pushes, failing about {-1000 - dist}. The shortest solve "
        "wins, so don't wander or repeat a push."
    )


def show(game: Sokoban, out: str = "", *, refused: bool = False) -> None:
    st = snapshot(game)
    if out:
        print(out)
    print(st["status"])
    legal = st["legal_pushes"]
    here = st["pushes_here"]
    doomed = st["doomed"]
    print(f"\nPushes possible now, with the square to stand on: {', '.join(legal) or 'none'}")

    if st["solved"]:
        action = "SOLVED — reply without calling bash with SOLVED."
    elif not legal:
        action = "No legal pushes left — reply without calling bash with STUCK."
    elif doomed:
        action = (
            f"This board can no longer be solved: {', '.join(doomed)} can never reach "
            "any goal from where it sits. Reply without calling bash with STUCK — pushing "
            "the other boxes cannot undo it, and only a rewind can."
        )
    elif here:
        action = (
            f"You can push {' or '.join(here)} from where you stand. To shove a "
            "different box, use `step <row> <col> <dir>` with the square from the list above."
        )
    else:
        action = (
            "No box is against you, so use `step <row> <col> <dir>` with the square listed "
            "for the push you want — one push this turn."
        )

    if legal and not st["solved"] and not doomed:
        action += f" {len(legal)} pushes are still legal, listed above, so do NOT reply STUCK."
    if refused and not st["solved"]:
        action = (
            "Your last turn was refused and stopped there, so nothing moved and this "
            "board is current. " + action
        )
    print(action)

    if ORDER.exists():
        meta = json.loads(ORDER.read_text(encoding="utf-8"))
        turns_used = int(meta.get("turns", 0))
        limit = meta.get("limit")
        print(f"\n{_scoreboard(st, turns_used, limit)}")
        if meta.get("order"):
            print(
                f"\nStanding order: lock {meta['order']}. Each box goes to the goal named for "
                "it, even when another goal is nearer, and the routes are yours."
            )
    if st["solved"]:
        print("SOLVED")


def _bump_turn() -> None:
    if ORDER.exists():
        meta = json.loads(ORDER.read_text(encoding="utf-8"))
        meta["turns"] = int(meta.get("turns", 0)) + 1
        ORDER.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    game: Sokoban = pickle.loads(PKL.read_bytes())
    try:
        if cmd == "show":
            show(game)
        elif cmd == "push":
            _bump_turn()
            out = game.push(sys.argv[2])
            save(game)
            show(game, out)
        elif cmd == "step":
            _bump_turn()
            r, c, d = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
            out1 = game.goto(r, c)
            out2 = game.push(d)
            save(game)
            show(game, f"{out1}\n{out2}")
        else:
            raise SystemExit(f"unknown command: {cmd}")
    except IllegalAction as exc:
        show(game, f"REFUSED: {exc}", refused=True)


if __name__ == "__main__":
    main()
