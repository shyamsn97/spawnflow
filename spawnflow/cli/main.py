"""Standalone stdlib-only `spawnflow` CLI client (installed into `<graph>/.bin/spawnflow`)."""

from __future__ import annotations

import argparse
import http.client
import importlib.metadata
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spawnflow import Graph


def _request(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    base = os.environ.get("SPAWNFLOW_URL", "").rstrip("/")
    if not base:
        print("error: SPAWNFLOW_URL is not set", file=sys.stderr)
        sys.exit(2)
    url = base + path
    headers = {"Accept": "application/json"}
    agent_id = os.environ.get("SPAWNFLOW_AGENT_ID")
    if agent_id:
        headers["X-RLM-Agent-Id"] = agent_id
    if "SPAWNFLOW_LEASE" in os.environ:
        headers["X-Spawnflow-Lease"] = os.environ["SPAWNFLOW_LEASE"]
    elif controller := os.environ.get("SPAWNFLOW_CONTROLLER"):
        headers["X-Spawnflow-Controller"] = controller
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, {"error": raw}


def _die_if_err(code: int, payload: Any) -> None:
    if code >= 400:
        msg = payload.get("error", payload) if isinstance(payload, dict) else payload
        print(f"error ({code}): {msg}", file=sys.stderr)
        sys.exit(1)


_TRANSPORT_ERRORS = (OSError, http.client.HTTPException, ValueError)


def _submit_exec(key: str, output: str, exit_code: int) -> None:
    result = dict(execution_id=key, output=output, exit_code=exit_code)
    # Only retry delivery, never the side effect.
    for _ in range(2):
        try:
            code, response = _request("POST", "/exec/complete", result)
        except _TRANSPORT_ERRORS as exc:
            error = str(exc)
            continue
        if code == 200 and isinstance(response, dict) and response.get("sha"):
            return
        error = response.get("error", response) if isinstance(response, dict) else response
        if code < 500:
            break
    sys.exit(f"error: command ran but history is unconfirmed (exec {key}): {error}")


def _capture_claude() -> None:
    """Deny native delegation locally. A denial must never launch replacement work."""
    from spawnflow.cli import CLAUDE_DELEGATION_TOOLS

    managed = os.environ.get("SPAWNFLOW_LEASE")
    if not managed and not os.environ.get("SPAWNFLOW_CONTROLLER"):
        return
    event = json.load(sys.stdin)
    if (
        event.get("hook_event_name") == "PreToolUse"
        and event.get("tool_name") in CLAUDE_DELEGATION_TOOLS
    ):
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "Only Spawnflow can delegate or coordinate agents. No action was taken. "
                            "Use spawnflow_spawn or spawnflow_fork with a stable key, or "
                            "`spawnflow spawn --key KEY ...`. Use spawnflow_send and spawnflow_wait to coordinate."
                        ),
                    }
                }
            )
        )
        return
    if managed:
        return  # Managed workers have their own stream. Never submit twice.
    # Never send the transcript path or unrelated session metadata.
    fields = (
        "hook_event_name",
        "session_id",
        "prompt_id",
        "agent_id",
        "cwd",
        "prompt",
        "tool_name",
        "tool_use_id",
        "tool_input",
        "tool_response",
        "error",
        "last_assistant_message",
        "usage",
    )
    body = {key: event[key] for key in fields if key in event}
    code, response = _request("POST", "/capture", body)
    _die_if_err(code, response)
    if event.get("hook_event_name") == "UserPromptSubmit":
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": (
                            "Spawnflow owns all agent delegation and coordination. Use spawnflow_spawn "
                            "or spawnflow_fork with a stable key, spawnflow_send and spawnflow_wait, "
                            "or the corresponding spawnflow CLI commands. Never launch agents directly "
                            "or use native delegation tools. Use ordinary local tools for your own work."
                        ),
                    }
                }
            )
        )


def _exec(cmd: str, no_snapshot: bool) -> None:
    import secrets
    import subprocess
    from contextlib import suppress

    if not os.environ.get("SPAWNFLOW_URL"):
        sys.exit("error: SPAWNFLOW_URL is not set")
    key = secrets.token_hex(16)
    cwd = str(Path.cwd().resolve())
    start = dict(
        execution_id=key,
        command=cmd,
        cwd=cwd,
        auto_capture=os.environ.get("SPAWNFLOW_AUTO_CAPTURE") == "1",
        snapshot=not no_snapshot,
    )
    if not os.environ.get("SPAWNFLOW_LEASE"):
        start["graph_dir"] = os.environ.get("SPAWNFLOW_GRAPH")
    started = False
    pending = True
    try:
        try:
            code, plan = _request("POST", "/exec/start", start)
        except _TRANSPORT_ERRORS as exc:
            sys.exit(f"error: exec preflight failed; command did not run: {exc}")
        if code >= 400:
            pending = False
            _die_if_err(code, plan)
        if (
            not isinstance(plan, dict)
            or plan.get("execution_id") != key
            or plan.get("cwd") != cwd
            or not isinstance(plan.get("append"), bool)
        ):
            sys.exit("error: invalid exec preflight response")
        pending = plan["append"]
        # Nested exec still validates the pin/lease, but the outer call owns capture.
        env = {**os.environ, "SPAWNFLOW_AUTO_CAPTURE": "1"}
        if "SPAWNFLOW_LEASE" in env:
            env.pop("SPAWNFLOW_CONTROLLER", None)
        try:
            started = True
            proc = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, env=env)
        except (OSError, ValueError) as exc:
            started = False
            sys.exit(f"error: cannot start Bash: {exc}")
        try:
            if pending:
                output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
                _submit_exec(key, output, proc.returncode)
                pending = False
        finally:
            sys.stdout.buffer.write(proc.stdout)
            sys.stderr.buffer.write(proc.stderr)
        if proc.returncode:
            sys.exit(proc.returncode if proc.returncode > 0 else 128 - proc.returncode)
    finally:
        if pending:
            with suppress(*_TRANSPORT_ERRORS):
                _request("POST", "/exec/cancel", dict(execution_id=key, started=started))


def run_swarm(
    graph_dir: Path,
    task: str,
    *,
    lead_spec: str,
    worker_spec: str | None = None,
    concurrency: int = 4,
    max_depth: int = 1,
    max_usd: float | None = None,
    minutes: float | None = None,
    workdir: Path | None = None,
    live_tree: bool = True,
    snapshot_workdir: bool = True,
) -> Graph:
    """Translate `spawnflow run` options into an ordinary SDK Flow."""
    from spawnflow import AgentProfile, Budget, Flow, Graph, LiveTree, MaxDepth, ShellHarness

    profiles = {
        "lead": AgentProfile(harness=ShellHarness.from_spec(lead_spec)),
        "worker": AgentProfile(harness=ShellHarness.from_spec(worker_spec or lead_spec)),
    }
    hooks: list[Any] = [MaxDepth(max_depth)]
    if max_usd is not None or minutes is not None:
        hooks.append(Budget(seconds=minutes * 60.0 if minutes is not None else None, usd=max_usd))
    g = Graph.open(graph_dir)
    flow = Flow(
        profiles=profiles, hooks=hooks, concurrency=concurrency, snapshot_workdir=snapshot_workdir
    )
    if not g.agents():
        workspace = (workdir or Path.cwd()).resolve()
        flow._disclose_snapshot(g, "lead", workspace)
        g.spawn("lead", task, name="lead", workdir=workspace, snapshot_workdir=snapshot_workdir)
    flow.run(g, consumers=[LiveTree()] if live_tree else [])
    return g


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ("graph", "skill", "mcp", "capture"):
        # The standalone graph shim ships a stdlib-only fallback package.
        bundle = Path(__file__).resolve().parent / "_spawnflow"
        if bundle.is_dir() and str(bundle) not in sys.path:
            sys.path.append(str(bundle))
    if raw_argv and raw_argv[0] == "graph":
        from spawnflow.cli import graph as graph_cli

        graph_cli.main(raw_argv[1:])
        return

    p = argparse.ArgumentParser(
        prog="spawnflow",
        description="Run agents and coordinate work in a shared graph.",
        epilog="Run spawnflow <command> --help for usage and examples.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name: str, summary: str, example: str = "") -> argparse.ArgumentParser:
        return sub.add_parser(
            name,
            help=summary,
            description=summary,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=f"Example: spawnflow {name} {example}" if example else None,
        )

    command("version", "Print spawnflow version")
    command("mcp", "Expose Spawnflow delegation tools over MCP stdio for this attachment")
    sk = command(
        "skill",
        "Locate, print, or install the bundled spawnflow skill and references",
        "install --target claude",
    )
    sk.add_argument(
        "action",
        choices=["path", "show", "install"],
        default="path",
        nargs="?",
        help="Print the directory (default), print SKILL.md, or copy the skill",
    )
    sk.add_argument(
        "--target",
        choices=["all", "cursor", "claude", "codex"],
        default="all",
        help="Installation target (default: all three user skill directories)",
    )

    sub.add_parser("graph", help="Inspect, checkpoint or fork a saved graph offline")
    capture = command("capture", "Forward a native host hook from stdin to a pinned graph")
    capture.add_argument("host", choices=["claude"])

    command("idle", "Pause after this turn until a message or wake event arrives")
    command("done", "Finish permanently after this turn; use idle if you may need to resume")

    sp = command(
        "spawn",
        "Start a child and print its ID and name",
        '--key review "Review the parser tests and report gaps"',
    )
    sp.add_argument(
        "--profile", help="Registered profile (default: parent's profile unless using --harness)"
    )
    sp.add_argument(
        "--harness",
        default=None,
        help="Dynamic harness spec (e.g. claude:opus, codex:gpt-5.4, cmd:...)",
    )
    sp.add_argument("--name", help="Child name (default: generated)")
    sp.add_argument(
        "--key",
        help="Retries by the same parent with this key return the original child, even if the task changes",
    )
    sp.add_argument(
        "--workdir",
        help="Child directory (default: parent's directory, or a separate copy with --fork)",
    )
    sp.add_argument(
        "--fork",
        action="store_true",
        help="Branch from the parent's current conversation instead of starting fresh",
    )
    sp.add_argument("--at", help="With --fork, select head or a unique node SHA prefix")
    sp.add_argument(
        "--shared-workdir",
        action="store_true",
        help="With --fork, share parent's workdir instead of copying it",
    )
    sp.add_argument("task", nargs="+", help="Instructions for the child")

    wa = command("wait", "Block until agents are IDLE or DONE", "--all --timeout 60")
    wa.add_argument(
        "targets", nargs="*", help="Agent names or IDs to wait for (default: all children)"
    )
    wa.add_argument("--all", action="store_true", help="Wait for all non-root agents in the graph")
    wa.add_argument(
        "--timeout", type=float, default=900.0, help="Max seconds to wait (default: 900)"
    )

    lq = command(
        "llm_query",
        "Query a model once, appending piped input to the prompt",
        '"Summarize:" < notes.txt',
    )
    lq.add_argument(
        "--model", default=None, help="Model override (e.g. gpt-5.4-mini, claude-sonnet-4-5)"
    )
    lq.add_argument("--system", default="", help="Optional system prompt")
    lq.add_argument("prompt", nargs="*", help="Prompt text (combined with stdin if piped)")

    command("status", "List agent IDs, names, profiles, states and working directories")

    sd = command("send", "Message an agent and wake it if idle", 'lead "Review ready"')
    sd.add_argument("target", help="Agent ID or unique name")
    sd.add_argument("message", nargs="+", help="Text delivered as a user message")

    pt = command(
        "put",
        "Share text from arguments or stdin and print the resulting key",
        'claims/parser --if-absent "$SPAWNFLOW_AGENT_ID"',
    )
    pt.add_argument(
        "--if-absent",
        action="store_true",
        help="Claim atomically: exit 0 on success; an existing key is unchanged (exit 1, 'already exists' on stderr)",
    )
    pt.add_argument("key", help="Overwrite this key, or end it with / to append a new entry")
    pt.add_argument("value", nargs="*", help="Text to store (default: read stdin)")

    gt = command("get", "Print shared text for one exact key", "claims/parser")
    gt.add_argument("key", help="Exact key to read")

    ls = command("list", "List shared entries and mark this prefix seen for the caller", "claims/")
    ls.add_argument("prefix", nargs="?", default="", help="Key prefix (default: all entries)")

    wt = command("watch", "Register a wake on shared writes (requires WatchWake)", "results/")
    wt.add_argument("prefix", help="Key prefix to watch")
    wt.add_argument("--match", help="Only wake if this substring occurs in the key or value")

    uw = command("unwatch", "Remove all watches for a prefix", "results/")
    uw.add_argument("prefix", help="Exact prefix previously passed to watch")

    command("ctx", "Show indexes and previews of messages in the current graph context")

    dr = command("drop", "Remove a graph message from the current context, preserving history", "3")
    dr.add_argument("index", type=int, help="Message index from spawnflow ctx")

    rp = command(
        "replace",
        "Change a graph message in the current context, preserving history",
        '3 "Summary: tests passed"',
    )
    rp.add_argument("index", type=int, help="Message index from spawnflow ctx")
    rp.add_argument("text", nargs="+", help="Replacement text")

    command("tools", "List host tools available in this run; use spawnflow call to invoke one")

    cl = command(
        "call",
        "Invoke a host tool and print its result",
        """llm_query '{"prompt":"What is 2+2?"}'""",
    )
    cl.add_argument("name", help="Tool name from spawnflow tools")
    cl.add_argument(
        "args",
        nargs="?",
        default="{}",
        help="JSON object of named arguments (default: {}); use - for stdin",
    )

    ex = command(
        "exec", "Run bash locally and record its command and output in the graph", '"python -V"'
    )
    ex.add_argument("--no-snapshot", action="store_true", help="Skip snapshotting workdir")
    ex.add_argument("command", nargs="+", help="Shell command, or - to read it from stdin")

    sv = command("serve", "Attach a graph for external workers until interrupted", "./run")
    sv.add_argument("graph_dir", help="Path to the Graph directory on disk")
    sv.add_argument("--host", default="127.0.0.1", help="New Engine host (default: 127.0.0.1)")
    sv.add_argument("--port", type=int, default=0, help="New Engine port (default: automatic)")

    wk = command(
        "worker",
        "Offer worker slots to a running graph",
        '--server "$SPAWNFLOW_URL" --harness claude',
    )
    wk.add_argument(
        "--server", required=True, help="Graph-scoped Server URL printed by `spawnflow serve`"
    )
    wk.add_argument("--profile", default="worker", help="Profile to claim (default: worker)")
    wk.add_argument(
        "--harness",
        choices=["bash", "claude", "codex", "pi"],
        default="bash",
        help="Harness implementation to run claimed turns (default: bash)",
    )
    wk.add_argument("--model", default="", help="Model name for the harness")
    wk.add_argument("--concurrency", type=int, default=4, help="Worker slots (default: 4)")

    up_p = command(
        "up",
        "Pin a graph on the shared Engine and print shell exports",
        "./run --default-harness claude",
    )
    up_p.add_argument("graph_dir", help="Path to the Graph directory on disk")
    up_p.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Disable workspace snapshots for this run and its children",
    )
    up_p.add_argument("--host", default="127.0.0.1", help="New Engine host (default: 127.0.0.1)")
    up_p.add_argument("--port", type=int, default=0, help="New Engine port (default: automatic)")
    up_p.add_argument(
        "--concurrency", type=int, default=4, help="Max concurrent turns (default: 4)"
    )
    up_p.add_argument(
        "--default-harness",
        default=None,
        help="Fallback harness spec when --harness is omitted on spawn",
    )

    dn_p = command(
        "down", "Release the graph pin created by spawnflow up; keep saved history", "./run"
    )
    dn_p.add_argument(
        "graph_dir", nargs="?", default=None, help="Path to Graph dir (default: $SPAWNFLOW_GRAPH)"
    )

    rn_p = command(
        "run",
        "Run a lead and workers, then print the tree and usage",
        './run --lead claude "Review the tests"',
    )
    rn_p.add_argument("graph_dir", help="Path to the Graph directory on disk")
    rn_p.add_argument(
        "--lead", required=True, help="Lead harness spec (e.g. claude:opus, codex:gpt-5.4)"
    )
    rn_p.add_argument(
        "--worker", default=None, help="Worker harness spec (default: same as --lead)"
    )
    rn_p.add_argument(
        "--concurrency", type=int, default=4, help="Max concurrent turns (default: 4)"
    )
    rn_p.add_argument(
        "--max-depth", type=int, default=1, help="Child generations allowed (default: 1)"
    )
    rn_p.add_argument("--max-usd", type=float, help="Optional reported cost budget in USD")
    rn_p.add_argument("--minutes", type=float, help="Optional wall-clock budget in minutes")
    rn_p.add_argument("--workdir", help="New lead's workspace (default: current directory)")
    rn_p.add_argument("--no-tree", action="store_true", help="Disable LiveTree terminal output")
    rn_p.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Disable workspace snapshots for this run and its children",
    )
    rn_p.add_argument("task", nargs="+", help="Task prompt for the lead agent")

    # argparse otherwise rejects `put KEY --if-absent VALUE` with a variadic value.
    if raw_argv[:1] == ["put"]:
        args = pt.parse_intermixed_args(raw_argv[1:], namespace=argparse.Namespace(cmd="put"))
    else:
        args = p.parse_args(raw_argv)

    if args.cmd == "version":
        try:
            print(importlib.metadata.version("spawnflow"))
        except importlib.metadata.PackageNotFoundError:
            print("0.0.0-dev")
        return

    if args.cmd == "skill":
        from spawnflow.skills import bundled_skill_dir, install_skill

        skill_dir = bundled_skill_dir()
        if args.action == "show":
            print((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
        elif args.action == "install":
            for dst in install_skill(args.target):
                print(f"installed {dst}")
        else:
            print(skill_dir)
        return

    if args.cmd == "idle":
        code, res = _request("POST", "/idle", {})
        _die_if_err(code, res)
        print("IDLE")
        return

    if args.cmd == "done":
        code, res = _request("POST", "/done", {})
        _die_if_err(code, res)
        print("DONE")
        return

    if args.cmd == "spawn":
        if args.at is not None and not args.fork:
            sp.error("--at requires --fork")
        if args.at is not None and args.shared_workdir:
            sp.error("--at cannot be combined with --shared-workdir")
        code, res = _request(
            "POST",
            "/spawn",
            {
                "profile": args.profile,
                "harness": args.harness,
                "name": args.name,
                "key": args.key,
                "workdir": str(Path(args.workdir).resolve()) if args.workdir else None,
                "fork": args.fork,
                "at": args.at,
                "shared_workdir": args.shared_workdir,
                "task": " ".join(args.task),
            },
        )
        _die_if_err(code, res)
        print(f"{res['id']} ({res['name']})")
        return

    if args.cmd == "wait":
        import time

        caller_id = os.environ.get("SPAWNFLOW_AGENT_ID", "")
        targets = set(args.targets)
        deadline = time.monotonic() + max(0.1, float(args.timeout))
        while True:
            code, res = _request("GET", "/status")
            _die_if_err(code, res)
            if res.get("error"):
                sys.exit(f"error: {res['error']}")
            agents = list(res.get("agents", []))
            if targets:
                watched = [a for a in agents if a["id"] in targets or a["name"] in targets]
            elif args.all:
                watched = [a for a in agents if a["id"] != caller_id]
            else:
                watched = [a for a in agents if a.get("parent_id") == caller_id]
                if not watched:
                    watched = [a for a in agents if a["id"] != caller_id]
            running = [a for a in watched if a.get("state") == "RUNNING"]
            if watched and not running:
                for a in watched:
                    print(f"{a['id']}\t{a['name']}\t{a['state']}")
                return
            if not watched and not targets:
                return
            if time.monotonic() >= deadline:
                still = ", ".join(f"{a['name']}({a['state']})" for a in running) or "none found"
                print(f"error: timed out waiting for agents: {still}", file=sys.stderr)
                sys.exit(1)
            time.sleep(0.2)

    if args.cmd == "llm_query":
        stdin_text = "" if sys.stdin.isatty() else sys.stdin.read()
        prompt_text = " ".join(args.prompt).strip()
        if stdin_text and prompt_text:
            full_prompt = f"{prompt_text}\n\n{stdin_text}"
        else:
            full_prompt = prompt_text or stdin_text
        if not full_prompt.strip():
            print("error: llm_query requires a prompt argument or piped stdin", file=sys.stderr)
            sys.exit(2)
        if os.environ.get("SPAWNFLOW_URL"):
            payload: dict[str, Any] = {"prompt": full_prompt}
            if args.model:
                payload["model"] = args.model
            if args.system:
                payload["system"] = args.system
            code, res = _request("POST", "/tool/llm_query", payload)
            _die_if_err(code, res)
            out = res.get("result")
            print(out if isinstance(out, str) else json.dumps(out))
        else:
            from spawnflow import llm_query

            print(llm_query(full_prompt, model=args.model, system=args.system))
        return

    if args.cmd == "status":
        code, res = _request("GET", "/status")
        _die_if_err(code, res)
        for a in res.get("agents", []):
            print(f"{a['id']}\t{a['name']}\t{a['profile']}\t{a['state']}\t{a['workdir']}")
        return

    if args.cmd == "send":
        code, res = _request(
            "POST",
            "/send",
            {"target": args.target, "message": " ".join(args.message)},
        )
        _die_if_err(code, res)
        print(f"sent to {res['target']}")
        return

    if args.cmd == "put":
        val = " ".join(args.value) if args.value else sys.stdin.read()
        code, res = _request(
            "POST",
            "/put",
            {"key": args.key, "value": val, "if_absent": args.if_absent},
        )
        if code == 409:
            print(f"already exists: {res.get('key')} = {res.get('existing')}", file=sys.stderr)
            sys.exit(1)
        _die_if_err(code, res)
        print(res["key"])
        return

    if args.cmd == "get":
        q = urllib.parse.urlencode({"key": args.key})
        code, res = _request("GET", f"/get?{q}")
        _die_if_err(code, res)
        print(res.get("value", ""))
        return

    if args.cmd == "list":
        q = urllib.parse.urlencode({"prefix": args.prefix})
        code, res = _request("GET", f"/list?{q}")
        _die_if_err(code, res)
        for e in res.get("entries", []):
            tag = "[NEW] " if e.get("new") else ""
            preview = str(e.get("value", "")).splitlines()[0][:120] if e.get("value") else ""
            print(f"{e['key']}\t{e.get('author') or 'host'}\t{tag}{preview}")
        return

    if args.cmd == "watch":
        code, res = _request("POST", "/watch", {"prefix": args.prefix, "match": args.match})
        _die_if_err(code, res)
        print(f"watching {args.prefix}")
        return

    if args.cmd == "unwatch":
        code, res = _request("POST", "/unwatch", {"prefix": args.prefix})
        _die_if_err(code, res)
        print(f"unwatched {args.prefix}")
        return

    if args.cmd == "ctx":
        code, res = _request("GET", "/ctx")
        _die_if_err(code, res)
        for m in res.get("messages", []):
            print(f"[{m['index']}] {m['role']} ({m['chars']} chars): {m['preview']}")
        return

    if args.cmd == "drop":
        code, res = _request("POST", "/drop", {"index": args.index})
        _die_if_err(code, res)
        print(f"dropped {args.index}")
        return

    if args.cmd == "replace":
        code, res = _request("POST", "/replace", {"index": args.index, "text": " ".join(args.text)})
        _die_if_err(code, res)
        print(f"replaced {args.index}")
        return

    if args.cmd == "tools":
        code, res = _request("GET", "/tools")
        _die_if_err(code, res)
        for name, meta in res.get("tools", {}).items():
            doc = f" — {meta['doc']}" if meta.get("doc") else ""
            print(f"{name}{meta.get('signature', '()')}{doc}")
        return

    if args.cmd == "call":
        raw_args = sys.stdin.read() if args.args == "-" else args.args
        try:
            payload = json.loads(raw_args)
        except ValueError as exc:
            print(f"error: args must be JSON ({exc})", file=sys.stderr)
            sys.exit(2)
        code, res = _request("POST", f"/tool/{args.name}", payload)
        _die_if_err(code, res)
        out = res.get("result")
        print(out if isinstance(out, str) else json.dumps(out))
        return

    if args.cmd == "mcp":
        from spawnflow.cli import mcp

        mcp.main()
        return

    if args.cmd == "capture":
        _capture_claude()
        return

    if args.cmd == "exec":
        cmd = sys.stdin.read() if args.command == ["-"] else " ".join(args.command)
        _exec(cmd, args.no_snapshot)
        return

    if args.cmd == "serve":
        import signal
        import time

        from spawnflow import Graph, Server

        g = Graph.open(args.graph_dir)
        srv = Server(g, host=args.host, port=args.port).start()
        print(f"spawnflow graph attached at {srv.url} (graph: {g.dir})", flush=True)
        stop = False

        def _handle(_sig: int, _frame: Any) -> None:
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        try:
            while not stop:
                time.sleep(0.2)
        finally:
            srv.close()
        return

    if args.cmd == "worker":
        import asyncio

        from spawnflow import BashHarness, ShellHarness, Worker

        harness: Any
        if args.harness == "bash":
            harness = BashHarness(model=args.model)
        else:
            harness = ShellHarness.from_spec(f"{args.harness}:{args.model}")
        worker = Worker(args.server, {args.profile: harness}, concurrency=args.concurrency)
        print(
            f"spawnflow worker {worker.worker_id} -> {worker.server_url} "
            f"(profile={args.profile}, harness={args.harness})",
            flush=True,
        )
        try:
            asyncio.run(worker.serve_forever())
        except KeyboardInterrupt:
            pass
        return

    if args.cmd == "up":
        from spawnflow.client.daemon import format_exports, start_daemon

        meta = start_daemon(
            Path(args.graph_dir),
            host=args.host,
            port=args.port,
            concurrency=args.concurrency,
            default_harness_spec=args.default_harness,
            snapshot_workdir=not args.no_snapshot,
        )
        print(format_exports(meta))
        return

    if args.cmd == "down":
        from spawnflow.client.daemon import stop_daemon

        target_dir = args.graph_dir or os.environ.get("SPAWNFLOW_GRAPH")
        if not target_dir:
            print("error: specify graph_dir or set SPAWNFLOW_GRAPH", file=sys.stderr)
            sys.exit(2)
        stopped = stop_daemon(Path(target_dir))
        print("stopped" if stopped else "not running")
        return

    if args.cmd == "run":
        g = run_swarm(
            Path(args.graph_dir),
            " ".join(args.task),
            lead_spec=args.lead,
            worker_spec=args.worker,
            concurrency=args.concurrency,
            max_depth=args.max_depth,
            max_usd=args.max_usd,
            minutes=args.minutes,
            workdir=Path(args.workdir) if args.workdir else None,
            live_tree=not args.no_tree,
            snapshot_workdir=not args.no_snapshot,
        )
        print(g.format_tree())
        print(g.usage())
        return


if __name__ == "__main__":
    main()
