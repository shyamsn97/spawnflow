"""Autoresearch on spawnflow: sibling `archive/` (individuals) + lineage-rich `graph/` (history).

Directory layout under `--out-dir`:
    archive/
        baseline/  (seed files + meta.json)
        t001/      (train.py + meta.json)
        t002/      (train.py + meta.json)
    graph/         (spawnflow Graph: agents, kv/trials/, objects/, events.jsonl)

Each wave (planner mode):
1. `planner` calls `spawnflow call trials` (best-first leaderboard read from `graph/kv/trials/`),
   forms `parallel` orthogonal hypotheses, and launches implementers via `spawnflow call spawn_trial`
   (which materializes `archive/<base_trial>/` into a fresh workdir and stamps `base_trial` on the
   child agent node).
2. Each `implementer` edits `train.py` in its pre-populated workdir, calls `spawnflow call submit_trial`
   on a Modal GPU (which writes `archive/tNNN/`, computes the unified diff vs `parent_trial`, and
   records full metrics + `parent_trial` + `archive_ref` + `diff` in `graph/kv/trials/tNNN`),
   fixes crashes once if needed, reports to `planner`, and runs `spawnflow done`.
3. Once all wave implementers finish, `spawnflow` wakes `planner` for the next wave until
   `max_submissions` trials are completed.

Usage:
    uv run --with modal python examples/autoresearch/run.py --parallel 4 --max-submissions 20 --gpu A10G
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

AUTORESEARCH_DIR = Path(__file__).resolve().parent
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

import modal_runner  # noqa: E402

from spawnflow import (  # noqa: E402
    DEFAULT_PROMPT,
    AgentProfile,
    AutoResume,
    Budget,
    ClaudeCodeHarness,
    CodexHarness,
    Compact,
    Flow,
    Graph,
    LocalBashRunner,
    MaxDepth,
)

TASK_FILES = ("prepare.py", "train.py", "program.md", "pyproject.toml", "uv.lock")
MAX_DIFF_CHARS = 8_000


class _LongBashRunner(LocalBashRunner):
    async def run(self, workdir, command, *, timeout=600.0, env=None, bin_dir=None):
        return await super().run(
            workdir, command, timeout=max(float(timeout), 600.0), env=env, bin_dir=bin_dir
        )


PLANNER_TASK = """\
You plan autoresearch trials to minimize `val_bpb` on Modal `{gpu}` GPUs.
Read `program.md` and `train.py` first. Baseline unmodified `train.py` on `{gpu}`:
  val_bpb={baseline_bpb:.6f}, num_steps={baseline_steps}, total_tokens_M={baseline_tokens}, peak_vram_mb={baseline_vram}.

Budget: {max_submissions} total GPU trials, run in parallel waves of {parallel} implementers.

Each wave:
1. Run `spawnflow call trials` to inspect all completed trials ranked best-first (with metrics,
   `parent_trial`, `archive_ref`, and `stdout_tail`) and see how many submissions are left (`left`).
2. If `left == 0`, write a concise summary of what worked to `spawnflow put summary/final "..."`
   and run `spawnflow done`.
3. Otherwise, design `min(left, {parallel})` ORTHOGONAL, non-overlapping hypotheses that cite
   actual numbers from the logs (loss still falling? VRAM headroom? throughput/steps? model
   architecture like RoPE/SwiGLU/RMSNorm/depth/width/weight-tying vs optimizer/Muon/AdamW/LR
   schedule/batch size/torch.compile). Avoid repeating already-tested tweaks; a plateau means
   try a genuinely different axis.
4. Launch all `min(left, {parallel})` implementers in ONE bash command using `spawn_trial`,
   passing `base_trial` (`"baseline"` or any prior trial ID like `"t001"` — its `train.py` is
   automatically checked out into the implementer's workspace and recorded in the graph lineage):
   ```bash
   spawnflow call spawn_trial '{{"name": "w1_0", "base_trial": "baseline", "hypothesis": "...", "change": "short 4-word label"}}'
   ```
5. Immediately run `spawnflow idle` after launching the wave so you sleep at 0 tokens while the
   Modal GPU trials run. Each implementer will `spawnflow send planner` when its trial finishes.
   Only launch the next wave once all implementers from the current wave have finished (check
   `spawnflow status` or `spawnflow call trials`)."""

IMPLEMENTER_SYSTEM_EXTRA = """\

You are an autoresearch `implementer` running a single GPU trial on Modal.
Your current working directory is ALREADY populated with the exact task files of your `base_trial`
(`prepare.py`, `train.py`, `program.md`, `pyproject.toml`, `uv.lock`).
1. Inspect `./train.py` and edit ONLY `train.py` (never `prepare.py`), changing just what your
   hypothesis specifies.
2. Submit your workspace for Modal GPU training (~3-4 min):
   `spawnflow call submit_trial "$(python3 -c 'import json, os; print(json.dumps({{"workdir": os.getcwd(), "agent": os.environ["SPAWNFLOW_AGENT_ID"], "hypothesis": "...", "change": "..."}}))')"`
3. If `status` is `"crashed"`, inspect `stdout_tail` / `stderr_tail`, fix `train.py`, and call
   `submit_trial` ONCE more.
4. Report your result to the planner via:
   `spawnflow send planner "done: <trial> val_bpb=<val_bpb> (<status>) — <change>"`
   and immediately run `spawnflow done`."""

FORUM_PEER_TASK = """\
You are `{name}`, one of {parallel} equal research agents minimizing `val_bpb` on Modal `{gpu}` GPUs.
Read `program.md` and `train.py` first. Baseline unmodified `train.py` on `{gpu}`:
  val_bpb={baseline_bpb:.6f}, num_steps={baseline_steps}, total_tokens_M={baseline_tokens}, peak_vram_mb={baseline_vram}.

Shared budget: {max_submissions} total GPU trials across the team.

Team forum (pure-pull — no manager):
- `spawnflow list forum/` — scan post titles cheaply (`[NEW]` marks unread posts since your last check)
- `spawnflow get <key>` — read a full post that looks promising
- `spawnflow put forum/ "<one-line title with val_bpb>\\n<concise findings & trial id>"` — share wins & dead ends

Each iteration:
1. Run `spawnflow list forum/` and `spawnflow call trials` (ranked best-first with `left` submissions,
   `parent_trial`, `archive_ref`, and loss tails).
2. If `left == 0`, run `spawnflow done`.
3. Optionally base your next edit on a prior trial (`"baseline"` or `"tNNN"`):
   `spawnflow call checkout_trial "$(python3 -c 'import json, os; print(json.dumps({{"trial": "t001", "workdir": os.getcwd(), "agent": os.environ["SPAWNFLOW_AGENT_ID"]}}))')"`
4. Edit ONLY `train.py` for an orthogonal, high-leverage hypothesis and submit:
   `spawnflow call submit_trial "$(python3 -c 'import json, os; print(json.dumps({{"workdir": os.getcwd(), "agent": os.environ["SPAWNFLOW_AGENT_ID"], "hypothesis": "...", "change": "..."}}))')"`
5. Post a titled summary (first line = title + val_bpb) to `spawnflow put forum/ ...` so peers can build on wins or avoid dead ends.
6. Keep iterating while `left > 0`."""


def _load_baseline(gpu: str) -> dict[str, Any]:
    path = AUTORESEARCH_DIR / "baselines" / f"{gpu}.json"
    if not path.exists():
        raise SystemExit(f"no baseline for {gpu}: expected {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _populate_workdir(archive_dir: Path, base_trial: str, dst: Path) -> None:
    """Materialize `archive/baseline/` + `archive/<base_trial>/train.py` into `dst`."""
    base_dir = archive_dir / base_trial
    if not (base_dir / "train.py").is_file():
        raise ValueError(f"unknown base_trial {base_trial!r}: missing {base_dir / 'train.py'}")
    dst.mkdir(parents=True, exist_ok=True)
    baseline_dir = archive_dir / "baseline"
    for fname in TASK_FILES:
        src = base_dir / fname if (base_dir / fname).is_file() else baseline_dir / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)


def _unified_diff(parent_path: Path, child_path: Path, parent_ref: str, child_ref: str) -> str:
    if not parent_path.is_file() or not child_path.is_file():
        return ""
    a_lines = parent_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    b_lines = child_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    diff = "".join(
        difflib.unified_diff(
            a_lines,
            b_lines,
            fromfile=f"a/{parent_ref}/train.py",
            tofile=f"b/{child_ref}/train.py",
            n=2,
        )
    )
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]\n"
    return diff


def _all_trials(g: Graph) -> list[dict[str, Any]]:
    """Read all trial records directly from `graph/kv/trials/`."""
    out: list[dict[str, Any]] = []
    for entry in g.list("trials/"):
        raw = entry.get("value") if isinstance(entry, dict) else getattr(entry, "value", None)
        if not isinstance(raw, str):
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Autoresearch on Modal via spawnflow (planner or forum)")
    p.add_argument("--mode", choices=["planner", "forum"], default="planner")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--max-submissions", type=int, default=20)
    p.add_argument("--gpu", default="A10G")
    p.add_argument("--model", default="gpt-5.4")
    p.add_argument("--implementer-model", default=None)
    p.add_argument("--planner-harness", choices=["bash", "codex", "claude"], default="bash")
    p.add_argument("--implementer-harness", choices=["bash", "codex", "claude"], default="bash")
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--max-usd", type=float, default=20.0)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (Path("examples/_runs/autoresearch") / time.strftime("%Y%m%d-%H%M%S")).resolve()
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)

    archive_dir = out_dir / "archive"
    baseline_dir = archive_dir / "baseline"
    baseline_dir.mkdir(parents=True)
    for fname in TASK_FILES:
        src = AUTORESEARCH_DIR / fname
        if src.exists():
            shutil.copy2(src, baseline_dir / fname)

    base = _load_baseline(args.gpu)
    baseline_bpb = float(base["val_bpb"])
    baseline_meta = {
        "trial": "baseline",
        "parent_trial": None,
        "agent_id": None,
        "agent_name": "baseline",
        "archive_ref": "archive/baseline",
        "parent_archive_ref": None,
        "status": "succeeded",
        "val_bpb": baseline_bpb,
        "delta_vs_baseline": 0.0,
        "best_bpb": baseline_bpb,
        "improved": False,
        "change": "baseline",
        "hypothesis": "Unmodified baseline train.py",
        "num_steps": base.get("num_steps"),
        "total_tokens_M": base.get("total_tokens_M"),
        "peak_vram_mb": base.get("peak_vram_mb"),
        "num_params_M": base.get("num_params_M"),
        "training_seconds": base.get("training_seconds"),
        "gpu": args.gpu,
        "ts": time.time(),
    }
    (baseline_dir / "meta.json").write_text(
        json.dumps(baseline_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    modal_cfg = modal_runner.ModalConfig(
        app_name="spawnflow-autoresearch",
        gpu=args.gpu,
        parallel=args.parallel,
    )
    print(f"Preflight Modal ({args.gpu})...", flush=True)
    modal_runner.preflight(modal_cfg)
    print(f"Modal ready. Baseline {args.gpu} val_bpb = {baseline_bpb:.6f}", flush=True)
    print(f"Run dir: {out_dir}", flush=True)

    run_id = f"sfp-{int(time.time())}"
    g = Graph.open(out_dir / "graph")
    g.put("trials/baseline", json.dumps(baseline_meta), author=None)

    if args.mode == "forum":
        for i in range(args.parallel):
            name = f"agent_{i}"
            wd = g.store.workdirs_dir / name
            _populate_workdir(archive_dir, "baseline", wd)
            peer = g.spawn(
                "peer",
                FORUM_PEER_TASK.format(
                    name=name,
                    gpu=args.gpu,
                    baseline_bpb=baseline_bpb,
                    baseline_steps=base.get("num_steps"),
                    baseline_tokens=base.get("total_tokens_M"),
                    baseline_vram=base.get("peak_vram_mb"),
                    max_submissions=args.max_submissions,
                    parallel=args.parallel,
                ),
                name=name,
                workdir=wd,
            )
            peer.tag(base_trial="baseline", base_archive_ref="archive/baseline", trials=[])
    else:
        planner_wd = g.store.workdirs_dir / "planner"
        _populate_workdir(archive_dir, "baseline", planner_wd)
        g.spawn(
            "planner",
            PLANNER_TASK.format(
                gpu=args.gpu,
                baseline_bpb=baseline_bpb,
                baseline_steps=base.get("num_steps"),
                baseline_tokens=base.get("total_tokens_M"),
                baseline_vram=base.get("peak_vram_mb"),
                max_submissions=args.max_submissions,
                parallel=args.parallel,
            ),
            name="planner",
            workdir=planner_wd,
        )

    lock = threading.Lock()
    state: dict[str, Any] = {"submitted": 0, "best_bpb": baseline_bpb, "best_trial": "baseline"}
    flow_holder: dict[str, Flow] = {}

    def trials() -> dict[str, Any]:
        """Return all trials from `graph/kv/trials/` ranked best-first, plus remaining budget."""
        with lock:
            left = max(0, args.max_submissions - state["submitted"])
            best_bpb = state["best_bpb"]
        all_rows = _all_trials(g)
        ranked = sorted(
            all_rows,
            key=lambda r: (r.get("val_bpb") is None, float(r["val_bpb"]) if r.get("val_bpb") is not None else 0.0),
        )
        # Keep the leaderboard compact for LLM prompts (full diff stays in graph/kv/trials/<id>).
        summary = [
            {
                "trial": r.get("trial"),
                "parent_trial": r.get("parent_trial"),
                "agent": r.get("agent_name") or r.get("agent_id"),
                "status": r.get("status"),
                "val_bpb": r.get("val_bpb"),
                "delta_vs_baseline": r.get("delta_vs_baseline"),
                "change": r.get("change"),
                "hypothesis": r.get("hypothesis"),
                "archive_ref": r.get("archive_ref"),
                "num_steps": r.get("num_steps"),
                "peak_vram_mb": r.get("peak_vram_mb"),
                "stdout_tail": r.get("stdout_tail", ""),
            }
            for r in ranked
        ]
        return {
            "left": left,
            "baseline_bpb": baseline_bpb,
            "best_bpb": best_bpb,
            "trials": summary,
        }

    async def spawn_trial(
        name: str,
        hypothesis: str,
        change: str = "",
        base_trial: str = "baseline",
        parent: str = "planner",
    ) -> dict[str, Any]:
        """Spawn an implementer pre-populated with `archive/<base_trial>/` and stamped lineage."""
        with lock:
            left = max(0, args.max_submissions - state["submitted"])
        if left == 0:
            return {"status": "budget_exhausted", "error": f"all {args.max_submissions} submissions are used"}

        base_trial = (base_trial or "baseline").strip()
        if not (archive_dir / base_trial / "train.py").is_file():
            return {"status": "error", "error": f"unknown base_trial {base_trial!r}"}

        wd = g.store.workdirs_dir / name
        _populate_workdir(archive_dir, base_trial, wd)

        parent_agent = g.agent(parent) if parent else None
        task = (
            f"Base trial: {base_trial} (already checked out in your working directory).\n"
            f"Hypothesis: {hypothesis}\n"
            f"Change label: {change or hypothesis[:60]}"
        )
        child = g.spawn(
            "implementer",
            task,
            name=name,
            parent=parent_agent,
            workdir=wd,
            key=name,
        )
        child.tag(
            base_trial=base_trial,
            base_archive_ref=f"archive/{base_trial}",
            trials=list(child.meta.get("trials") or []),
        )
        flow_obj = flow_holder.get("flow")
        if flow_obj is not None:
            flow_obj.wake(g)
        return {
            "status": "spawned",
            "agent_id": child.id,
            "name": child.name,
            "base_trial": base_trial,
            "base_archive_ref": f"archive/{base_trial}",
        }

    async def checkout_trial(trial: str, workdir: str, agent: str = "") -> dict[str, Any]:
        """Overlay `archive/<trial>/train.py` into `workdir` and update agent's `base_trial` meta."""
        trial = (trial or "baseline").strip()
        src = archive_dir / trial / "train.py"
        if not src.is_file():
            return {"status": "error", "error": f"unknown trial {trial!r}"}
        wd = Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, wd / "train.py")
        if agent:
            try:
                g.agent(agent).tag(base_trial=trial, base_archive_ref=f"archive/{trial}")
            except KeyError:
                pass
        return {"status": "ok", "base_trial": trial, "base_archive_ref": f"archive/{trial}"}

    async def submit_trial(
        workdir: str,
        hypothesis: str = "",
        change: str = "",
        agent: str = "",
        base_trial: str | None = None,
    ) -> dict[str, Any]:
        """Archive `workdir/train.py`, run Modal GPU training, and record lineage + diff in `graph/`."""
        wd = Path(workdir).resolve()
        if not (wd / "train.py").is_file():
            return {"status": "error", "error": f"train.py not found in {wd}"}

        with lock:
            if state["submitted"] >= args.max_submissions:
                return {
                    "status": "budget_exhausted",
                    "left": 0,
                    "error": f"all {args.max_submissions} submissions are used",
                }
            state["submitted"] += 1
            trial_num = state["submitted"]

        trial_id = f"t{trial_num:03d}"
        agent_obj = None
        if agent:
            try:
                agent_obj = g.agent(agent)
            except KeyError:
                agent_obj = None
        agent_id = agent_obj.id if agent_obj is not None else (agent or wd.name)
        agent_name = agent_obj.name if agent_obj is not None else (agent or wd.name)

        parent_trial = (
            base_trial
            or (agent_obj.meta.get("base_trial") if agent_obj is not None else None)
            or "baseline"
        )
        parent_ref = f"archive/{parent_trial}"
        archive_ref = f"archive/{trial_id}"

        trial_dir = archive_dir / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wd / "train.py", trial_dir / "train.py")
        diff_text = _unified_diff(
            archive_dir / parent_trial / "train.py",
            trial_dir / "train.py",
            parent_ref,
            archive_ref,
        )

        stage_dir = out_dir / ".stage" / trial_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        for fname in TASK_FILES:
            src = wd / fname if (wd / fname).is_file() else baseline_dir / fname
            if src.is_file():
                shutil.copy2(src, stage_dir / fname)

        t0 = time.monotonic()
        try:
            res = await asyncio.to_thread(
                modal_runner.submit,
                modal_cfg,
                path=stage_dir,
                slug=agent_name,
                n=trial_num,
                run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001
            res = {"status": "crashed", "val_bpb": None, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        elapsed_s = round(time.monotonic() - t0, 1)

        val_bpb = res.get("val_bpb")
        improved = False
        with lock:
            if val_bpb is not None and float(val_bpb) < state["best_bpb"]:
                state["best_bpb"] = float(val_bpb)
                state["best_trial"] = trial_id
                improved = True
            best_bpb = state["best_bpb"]

        row = {
            "trial": trial_id,
            "parent_trial": parent_trial,
            "agent_id": agent_id,
            "agent_name": agent_name,
            "archive_ref": archive_ref,
            "parent_archive_ref": parent_ref,
            "change": change or hypothesis[:60],
            "hypothesis": hypothesis,
            "status": res.get("status", "unknown"),
            "val_bpb": val_bpb,
            "delta_vs_baseline": round(float(val_bpb) - baseline_bpb, 6)
            if val_bpb is not None
            else None,
            "best_bpb": best_bpb,
            "improved": improved,
            "diff": diff_text,
            "num_steps": res.get("num_steps"),
            "total_tokens_M": res.get("total_tokens_M"),
            "peak_vram_mb": res.get("peak_vram_mb"),
            "num_params_M": res.get("num_params_M"),
            "training_seconds": res.get("training_seconds"),
            "elapsed_s": elapsed_s,
            "gpu": args.gpu,
            "ts": time.time(),
            "stdout_tail": str(res.get("stdout") or res.get("stdout_tail") or "")[-1200:],
            "stderr_tail": str(res.get("stderr") or res.get("stderr_tail") or "")[-800:]
            if res.get("status") != "succeeded"
            else "",
        }

        # 1. Write standalone metadata inside archive/<trial_id>/meta.json
        archive_meta = {k: v for k, v in row.items() if k not in ("diff", "stdout_tail", "stderr_tail")}
        (trial_dir / "meta.json").write_text(
            json.dumps(archive_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # 2. Write full lineage + diff + metrics to graph/kv/trials/<trial_id>
        g.put(f"trials/{trial_id}", json.dumps(row), author=agent_id)
        if agent_obj is not None:
            prev_trials = list(agent_obj.meta.get("trials") or [])
            prev_trials.append(trial_id)
            agent_obj.tag(trials=prev_trials)

        star = " ★ NEW BEST" if improved else ""
        bpb_str = f"{val_bpb:.6f}" if val_bpb is not None else row["status"]
        print(
            f"[trial {trial_num:02d}/{args.max_submissions}] {trial_id} <- {parent_trial} "
            f"({agent_name}) val_bpb={bpb_str} (best={best_bpb:.6f}){star} — {row['change']}",
            flush=True,
        )
        return row

    def _make_profile(harness_name: str, model: str, extra_sys: str = "") -> AgentProfile:
        sys_prompt = DEFAULT_PROMPT + extra_sys
        if harness_name == "codex":
            return AgentProfile(harness=CodexHarness(model=model, timeout=900.0), system=sys_prompt)
        if harness_name == "claude":
            extra_args = ("--append-system-prompt", extra_sys) if extra_sys.strip() else ()
            per_peer_cap = args.max_usd / max(1, args.parallel) if args.max_usd else None
            return AgentProfile(
                harness=ClaudeCodeHarness(
                    model=model,
                    max_budget_usd=per_peer_cap,
                    timeout=900.0,
                    extra_args=extra_args,
                ),
                system=sys_prompt,
            )
        return AgentProfile(model=model, system=sys_prompt)

    impl_model = args.implementer_model or args.model
    hooks: list[Any] = [
        MaxDepth(1),
        Budget(seconds=args.minutes * 60.0, usd=args.max_usd),
        Compact(max_tokens=60_000, keep_recent=6),
    ]
    if args.mode == "forum":
        hooks.append(
            AutoResume(
                prompt=(
                    "[auto-resume: check `spawnflow list forum/` and `spawnflow call trials`. "
                    "If left == 0, run `spawnflow done`. Otherwise checkout a promising base trial or "
                    "try a new idea on train.py, submit_trial, and post titled findings to `spawnflow put forum/ ...`.]"
                ),
                profiles=("peer",),
            )
        )
    flow = Flow(
        profiles={
            "planner": _make_profile(args.planner_harness, args.model),
            "peer": _make_profile(args.planner_harness, args.model),
            "implementer": _make_profile(
                args.implementer_harness,
                impl_model,
                IMPLEMENTER_SYSTEM_EXTRA,
            ),
        },
        tools={
            "spawn_trial": spawn_trial,
            "checkout_trial": checkout_trial,
            "submit_trial": submit_trial,
            "trials": trials,
        },
        hooks=hooks,
        concurrency=args.parallel + 1,
        runner=_LongBashRunner(),
    )
    flow_holder["flow"] = flow

    started = time.monotonic()
    flow.run(g)
    elapsed_min = (time.monotonic() - started) / 60.0
    shutil.rmtree(out_dir / ".stage", ignore_errors=True)

    print(
        f"\nFinished in {elapsed_min:.1f} min | Best val_bpb: {state['best_bpb']:.6f} "
        f"({state['best_trial']}) vs baseline {baseline_bpb:.6f}"
    )
    print(f"Archive: {archive_dir}")
    print(f"Graph:   {out_dir / 'graph'}")
    print(f"Usage:   {g.usage()}")
    print("\n" + g.format_tree())


if __name__ == "__main__":
    main()
