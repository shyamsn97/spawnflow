"""Offline `spawnflow graph <dir> <subcmd>` CLI. Inspections are read-only."""

from __future__ import annotations

import argparse
import base64
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any

from spawnflow.graph import Agent, Graph, Message, Node, NodeState
from spawnflow.graph.store import SKIP_DIRS

DEFAULT_GREP_MAX = 50
PREVIEW_CHARS = 200
KV_PREVIEW_CHARS = 120


def _die(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def _open_graph(path_str: str, *, readonly: bool = True) -> Graph:
    p = Path(path_str)
    if not p.exists():
        _die(f"graph directory does not exist: {p}", code=2)
    if not p.is_dir():
        _die(f"not a directory: {p}", code=2)
    if not readonly and not (p / "agents").is_dir():
        _die(f"not a saved graph: {p}", code=2)
    return Graph.open(p, readonly=readonly)


def _agent_names(g: Graph) -> dict[str, str]:
    return {a.id: a.name for a in g.agents()}


def _resolve_agent(g: Graph, ident: str) -> Agent:
    try:
        return g.agent(ident)
    except KeyError:
        _die(f"unknown agent {ident!r}", code=1)
        raise AssertionError("unreachable")


def _resolve_author(names: dict[str, str], author_id: str | None) -> str:
    if not author_id:
        return "host"
    return names.get(author_id, author_id)


def _graph_start_ts(g: Graph, events: list[Any] | None = None) -> float:
    candidates: list[float] = [a.created_at for a in g.agents() if a.created_at > 0]
    if events:
        first_ts = float(events[0].ts)
        if first_ts > 0:
            candidates.append(first_ts)
    if candidates:
        return min(candidates)
    if events is None:
        evs = g.events()
        if evs and evs[0].ts > 0:
            return float(evs[0].ts)
    return 0.0


def _fmt_rel(ts: float, t0: float) -> str:
    if ts <= 0 or t0 <= 0:
        return "+0.0s"
    return f"+{max(0.0, ts - t0):.1f}s"


def _agent_root_index(hist: list[Node], agent_id: str) -> int:
    for i, n in enumerate(hist):
        if n.agent_id == agent_id:
            return i
    return 0


def _resolve_node(agent: Agent, ref: str | None) -> Node:
    hist = agent.history
    if not hist:
        _die(f"agent {agent.name!r} has no history", code=1)
    if ref is None or ref == "":
        return hist[-1]

    steps = 0
    base = ref
    if "~" in ref:
        base, tilde_part = ref.split("~", 1)
        if tilde_part == "":
            steps = 1
        else:
            try:
                steps = int(tilde_part)
                if steps < 0:
                    raise ValueError
            except ValueError:
                _die(f"invalid parent offset in {ref!r}", code=2)

    low = base.lower()
    if low == "head" or low == "":
        base_idx = len(hist) - 1
    elif low in ("root", "spawn"):
        base_idx = _agent_root_index(hist, agent.id)
    else:
        matches = [i for i, n in enumerate(hist) if n.sha.startswith(low)]
        if not matches:
            _die(f"unknown sha {ref!r} for agent {agent.name!r}", code=1)
        if len(matches) > 1:
            preview = ", ".join(hist[i].sha[:8] for i in matches[:5])
            _die(f"ambiguous sha prefix {base!r} (matches: {preview})", code=1)
        base_idx = matches[0]

    target_idx = base_idx - steps
    if target_idx < 0:
        _die(
            f"cannot walk {steps} parent(s) back from {base!r} (history length {len(hist)})", code=1
        )
    return hist[target_idx]


def _is_binary(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return True
    try:
        data.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _node_files(
    agent: Agent,
    node: Node,
    *,
    explicit_at: bool,
) -> tuple[dict[str, str] | None, Path | None]:
    """Return `(tree_map, fallback_workdir)` obeying strict snapshot semantics."""
    if node.tree_sha is not None:
        return agent.graph.store.read_tree(node.tree_sha), None
    if explicit_at:
        _die(
            f"no workspace snapshot recorded at {node.sha[:8]} "
            f"(enable AgentProfile(snapshot_workdir=True))",
            code=1,
        )
    wd = agent.workdir
    if wd.is_dir():
        return None, wd
    _die(
        f"no workspace snapshot recorded for {agent.name!r} and workdir {wd} does not exist "
        f"(enable AgentProfile(snapshot_workdir=True))",
        code=1,
    )
    raise AssertionError("unreachable")


def _iter_workdir_files(workdir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for p in workdir.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(workdir)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        out.append((rel.as_posix(), p))
    out.sort(key=lambda item: item[0])
    return out


def _single_line(text: str, limit: int) -> str:
    s = " ".join(text.splitlines()).strip()
    if len(s) > limit:
        return s[: limit - 3] + "..."
    return s


def _call_input(tc: dict[str, Any]) -> str:
    args = tc.get("input", {})
    if tc.get("name") in ("bash", "Bash") and isinstance(args, dict) and set(args) == {"command"}:
        return str(args["command"])
    return json.dumps(args, ensure_ascii=False)


def _msg_chars(m: Message) -> int:
    return len(m.text) + sum(len(_call_input(tc)) for tc in m.all_tool_calls)


def _result_info(m: Message) -> str:
    parts = []
    if m.call_id:
        parts.append(f"[call: {m.call_id}]")
    if m.outcome:
        parts.append(json.dumps(m.outcome, ensure_ascii=False))
    return " ".join(parts)


def _format_msg_compact(m: Message) -> str:
    parts: list[str] = []
    if m.text.strip():
        parts.append(_single_line(m.text, PREVIEW_CHARS))
    for tc in m.all_tool_calls:
        args = _single_line(_call_input(tc), PREVIEW_CHARS)
        parts.append(f"[{tc.get('name')}: {args}] ({tc.get('id')})")
    if info := _result_info(m):
        parts.append(_single_line(info, PREVIEW_CHARS))
    if not parts:
        return "(empty)"
    return " ".join(parts)


def _format_event_data(kind: str, data: dict[str, Any]) -> str:
    if not data:
        return ""
    if kind == "put":
        k = data.get("key", "")
        v = _single_line(str(data.get("value", "")), 80)
        return f"{k}={v}"
    if kind == "state":
        st = data.get("state", "")
        reason = data.get("reason", "")
        return f"{st} ({reason})" if reason else str(st)
    if kind in ("spawn", "fork"):
        name = data.get("name", "")
        prof = data.get("profile", "")
        return f"name={name} profile={prof}".strip()
    if kind == "step":
        tcs = data.get("tool_calls")
        if tcs:
            return _single_line("; ".join(str(c) for c in tcs), 120)
        if data.get("text"):
            return _single_line(str(data["text"]), 120)
    if kind == "message":
        text = _single_line(str(data.get("text", "")), 100)
        frm = data.get("from_agent_id")
        return f"from={frm}: {text}" if frm else text
    return _single_line(json.dumps(data, separators=(",", ":")), 120)


def _parse_range(spec: str, length: int) -> tuple[int, int]:
    if ":" in spec:
        a_str, b_str = spec.split(":", 1)
        try:
            start = int(a_str) if a_str != "" else 0
            end = int(b_str) if b_str != "" else length
        except ValueError:
            _die(f"invalid --range {spec!r} (expected A:B or index)", code=2)
        if start < 0:
            start = max(0, length + start)
        if end < 0:
            end = max(0, length + end)
        return start, end
    try:
        idx = int(spec)
    except ValueError:
        _die(f"invalid --range {spec!r} (expected A:B or index)", code=2)
    if idx < 0:
        idx = length + idx
    return idx, idx + 1


def _usage_dict(u: Any) -> dict[str, Any]:
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cached_tokens": u.cached_tokens,
        "total_tokens": u.total_tokens,
        "cost_usd": u.cost_usd,
    }


def _emit_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


# ---- subcommand handlers ----


def _cmd_tree(g: Graph, args: argparse.Namespace) -> None:
    if args.json:

        def walk(a: Agent) -> dict[str, Any]:
            return {
                "id": a.id,
                "name": a.name,
                "profile": a.profile,
                "state": a.state.value,
                "steps": a.steps,
                "usage": _usage_dict(a.usage),
                "children": [walk(c) for c in a.children()],
            }

        _emit_json([walk(top) for top in g.top_level_agents()])
        return

    out = g.format_tree()
    if out:
        print(out)


def _cmd_agents(g: Graph, args: argparse.Namespace) -> None:
    state_filter: NodeState | None = None
    if args.state:
        try:
            state_filter = NodeState(args.state.upper())
        except ValueError:
            valid = ", ".join(s.value for s in NodeState)
            _die(f"invalid --state {args.state!r} (valid: {valid})", code=2)

    agents = g.top_level_agents() if args.top else g.agents(state=state_filter)
    if args.top and state_filter is not None:
        agents = [a for a in agents if a.state == state_filter]

    if args.json:
        _emit_json(
            [
                {
                    "id": a.id,
                    "name": a.name,
                    "profile": a.profile,
                    "state": a.state.value,
                    "steps": a.steps,
                    "parent_id": a.parent_id,
                    "workdir": str(a.workdir),
                    "usage": _usage_dict(a.usage),
                }
                for a in agents
            ]
        )
        return

    for a in agents:
        u = a.usage
        print(
            f"{a.id}\t{a.name}\t{a.profile}\t{a.state.value}\t"
            f"{a.steps}\t{u.total_tokens}\t${u.cost_usd:.4f}\t{a.parent_id or '-'}"
        )


def _cmd_usage(g: Graph, args: argparse.Namespace) -> None:
    if args.agent:
        a = _resolve_agent(g, args.agent)
        u = a.usage
        if args.json:
            _emit_json({"agent_id": a.id, "agent_name": a.name, **_usage_dict(u)})
            return
        print(
            f"{a.name} ({a.id}): "
            f"in={u.input_tokens:,} out={u.output_tokens:,} "
            f"cached={u.cached_tokens:,} total={u.total_tokens:,} usd=${u.cost_usd:.4f}"
        )
        return

    total = g.usage()
    extra = g._extra_usage
    agents_only = g.usage(g.agents())
    if args.json:
        _emit_json(
            {
                "total": _usage_dict(total),
                "agents": _usage_dict(agents_only),
                "extra": _usage_dict(extra),
            }
        )
        return

    print(
        f"total:  in={total.input_tokens:,} out={total.output_tokens:,} "
        f"cached={total.cached_tokens:,} total={total.total_tokens:,} usd=${total.cost_usd:.4f}"
    )
    if extra.total_tokens > 0 or extra.cost_usd > 0.0:
        print(
            f"agents: in={agents_only.input_tokens:,} out={agents_only.output_tokens:,} "
            f"cached={agents_only.cached_tokens:,} total={agents_only.total_tokens:,} "
            f"usd=${agents_only.cost_usd:.4f}"
        )
        print(
            f"extra:  in={extra.input_tokens:,} out={extra.output_tokens:,} "
            f"cached={extra.cached_tokens:,} total={extra.total_tokens:,} usd=${extra.cost_usd:.4f}"
        )


def _cmd_kv(g: Graph, args: argparse.Namespace) -> None:
    names = _agent_names(g)
    entries = g.list(args.prefix)
    if args.json:
        _emit_json(
            [
                {
                    "key": str(e.get("key", "")),
                    "author": e.get("author"),
                    "author_name": _resolve_author(names, e.get("author")),
                    "ts": float(e.get("ts", 0.0)),
                    "value": str(e.get("value", "")),
                }
                for e in entries
            ]
        )
        return

    for e in entries:
        key = str(e.get("key", ""))
        author = _resolve_author(names, e.get("author"))
        val = str(e.get("value", ""))
        if args.full:
            print(f"{key}\t{author}\t{val}")
        else:
            first_line = val.splitlines()[0] if val else ""
            if len(first_line) > KV_PREVIEW_CHARS:
                first_line = first_line[: KV_PREVIEW_CHARS - 3] + "..."
            print(f"{key}\t{author}\t{first_line}")


def _cmd_get(g: Graph, args: argparse.Namespace) -> None:
    entry = g.get_entry(args.key)
    if entry is None:
        _die(f"key not found: {args.key}", code=1)
    names = _agent_names(g)
    if args.json:
        _emit_json(
            {
                "key": str(entry.get("key", args.key)),
                "author": entry.get("author"),
                "author_name": _resolve_author(names, entry.get("author")),
                "ts": float(entry.get("ts", 0.0)),
                "value": str(entry.get("value", "")),
            }
        )
        return
    val = str(entry.get("value", ""))
    print(val, end="" if val.endswith("\n") else "\n")


def _cmd_history(g: Graph, args: argparse.Namespace) -> None:
    a = _resolve_agent(g, args.agent)
    names = _agent_names(g)
    t0 = _graph_start_ts(g)
    hist = a.history
    indexed = list(enumerate(hist))
    if args.last is not None and args.last > 0:
        indexed = indexed[-args.last :]

    if args.json:
        _emit_json(
            [
                {
                    "index": idx,
                    "sha": n.sha,
                    "parent": n.parent,
                    "agent_id": n.agent_id,
                    "agent_name": names.get(n.agent_id, n.agent_id),
                    "op": n.op,
                    "state": n.state.value,
                    "messages": len(n.message_shas),
                    "tree_sha": n.tree_sha,
                    "usage": _usage_dict(n.usage),
                    "ts": n.ts,
                    "rel_time": _fmt_rel(n.ts, t0),
                    "meta": n.meta,
                }
                for idx, n in indexed
            ]
        )
        return

    for idx, n in indexed:
        op_col = f"{n.op} ({names.get(n.agent_id, n.agent_id)})" if n.agent_id != a.id else n.op
        tree_col = n.tree_sha[:8] if n.tree_sha else "-"
        gaps = n.meta.get("gaps")
        warning = f"\tgap: {'; '.join(gaps)}" if gaps else ""
        print(
            f"{idx}\t{n.sha[:8]}\t{op_col}\t{n.state.value}\t"
            f"{len(n.message_shas)}\t{tree_col}\t{n.usage.total_tokens:,} tok\t"
            f"{_fmt_rel(n.ts, t0)}{warning}"
        )


def _cmd_messages(g: Graph, args: argparse.Namespace) -> None:
    a = _resolve_agent(g, args.agent)
    node = _resolve_node(a, args.at)
    msgs = [Message.from_obj(msha, g.store.get_obj(msha)) for msha in node.message_shas]
    indexed = list(enumerate(msgs))

    if args.range is not None:
        start, end = _parse_range(args.range, len(msgs))
        indexed = [(i, m) for i, m in indexed if start <= i < end]
    if args.role:
        want = args.role.lower()
        indexed = [(i, m) for i, m in indexed if m.role.lower() == want]
    if args.last is not None and args.last > 0:
        indexed = indexed[-args.last :]

    if args.json:
        _emit_json(
            [
                {
                    "index": idx,
                    "sha": m.sha,
                    "role": m.role,
                    "text": m.text,
                    "tool_calls": list(m.all_tool_calls),
                    "call_id": m.call_id,
                    "outcome": m.outcome,
                    "usage": _usage_dict(m.usage),
                    **({"reasoning_items": list(m.reasoning_items)} if m.reasoning_items else {}),
                }
                for idx, m in indexed
            ]
        )
        return

    for idx, m in indexed:
        chars = _msg_chars(m)
        if not args.full:
            print(f"[{idx}] {m.role} ({chars} chars): {_format_msg_compact(m)}")
            continue

        print(f"[{idx}] {m.role} ({chars} chars):")
        if m.text:
            print(m.text)
        for tc in m.all_tool_calls:
            print(f"[{tc.get('name')}] ({tc.get('id')})\n{_call_input(tc)}")
        if info := _result_info(m):
            print(info)
        if args.reasoning and m.reasoning_items:
            print("[reasoning]")
            for item in m.reasoning_items:
                print(json.dumps(item, ensure_ascii=False))


def _cmd_events(g: Graph, args: argparse.Namespace) -> None:
    names = _agent_names(g)
    all_events = g.events(after_seq=args.after)
    t0 = _graph_start_ts(g, all_events)

    target_agent_id: str | None = None
    if args.agent:
        target_agent_id = _resolve_agent(g, args.agent).id

    kind_set: set[str] | None = None
    if args.kind:
        kind_set = {k.strip() for k in args.kind.split(",") if k.strip()}

    evs = all_events
    if kind_set is not None:
        evs = [e for e in evs if e.kind in kind_set]
    if target_agent_id is not None:
        evs = [e for e in evs if e.agent_id == target_agent_id]
    if args.last is not None and args.last > 0:
        evs = evs[-args.last :]

    if args.json:
        _emit_json(
            [
                {
                    **e.as_dict(),
                    "agent_name": _resolve_author(names, e.agent_id) if e.agent_id else None,
                    "rel_time": _fmt_rel(e.ts, t0),
                }
                for e in evs
            ]
        )
        return

    for e in evs:
        agent_col = _resolve_author(names, e.agent_id) if e.agent_id else "-"
        sha_col = e.sha[:8] if e.sha else "-"
        summary = _format_event_data(e.kind, e.data)
        print(f"{e.seq}\t{_fmt_rel(e.ts, t0)}\t{e.kind}\t{agent_col}\t{sha_col}\t{summary}")


def _cmd_files(g: Graph, args: argparse.Namespace) -> None:
    a = _resolve_agent(g, args.agent)
    explicit_at = args.at is not None
    node = _resolve_node(a, args.at)
    tree, wd = _node_files(a, node, explicit_at=explicit_at)

    entries: list[dict[str, Any]] = []
    if tree is not None:
        for rel in sorted(tree):
            sha = tree[rel]
            size = len(g.store.get_bytes(sha)) if (args.long or args.json) else None
            entries.append({"path": rel, "sha": sha, "size": size})
    else:
        assert wd is not None
        for rel, p in _iter_workdir_files(wd):
            size = p.stat().st_size if (args.long or args.json) else None
            entries.append({"path": rel, "sha": None, "size": size})

    if args.json:
        _emit_json(entries)
        return

    for e in entries:
        if args.long:
            print(f"{e['size']}\t{e['path']}")
        else:
            print(e["path"])


def _cmd_file(g: Graph, args: argparse.Namespace) -> None:
    a = _resolve_agent(g, args.agent)
    explicit_at = args.at is not None
    node = _resolve_node(a, args.at)
    tree, wd = _node_files(a, node, explicit_at=explicit_at)

    rel = Path(args.path).as_posix().lstrip("/")
    blob_sha: str | None = None
    if tree is not None:
        if rel not in tree:
            _die(f"file {rel!r} not found in snapshot {node.sha[:8]}", code=1)
        blob_sha = tree[rel]
        raw = g.store.get_bytes(blob_sha)
    else:
        assert wd is not None
        target = (wd / rel).resolve()
        try:
            target.relative_to(wd.resolve())
        except ValueError:
            _die(f"invalid file path {args.path!r}", code=2)
        if not target.is_file():
            _die(f"file {rel!r} not found in workdir {wd}", code=1)
        raw = target.read_bytes()

    if args.json:
        try:
            text = raw.decode("utf-8")
            _emit_json(
                {
                    "path": rel,
                    "sha": blob_sha,
                    "size": len(raw),
                    "encoding": "utf-8",
                    "content": text,
                }
            )
        except UnicodeDecodeError:
            _emit_json(
                {
                    "path": rel,
                    "sha": blob_sha,
                    "size": len(raw),
                    "encoding": "base64",
                    "content": base64.b64encode(raw).decode("ascii"),
                }
            )
        return

    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()


def _path_matches_filters(rel: str, filters: list[str]) -> bool:
    if not filters:
        return True
    for raw_f in filters:
        f = Path(raw_f).as_posix().lstrip("/").rstrip("/")
        if rel == f or rel.startswith(f + "/"):
            return True
    return False


def _cmd_diff(g: Graph, args: argparse.Namespace, extra_paths: list[str]) -> None:
    a = _resolve_agent(g, args.agent)
    hist = a.history
    root_idx = _agent_root_index(hist, a.id)

    if args.sha1 is None:
        n1 = next((n for n in hist[root_idx:] if n.tree_sha is not None), None)
        if n1 is None:
            _die(
                f"no workspace snapshots recorded for {a.name!r} "
                f"(enable AgentProfile(snapshot_workdir=True))",
                code=1,
            )
    else:
        n1 = _resolve_node(a, args.sha1)
        if n1.tree_sha is None:
            _die(
                f"no workspace snapshot recorded at {n1.sha[:8]} "
                f"(enable AgentProfile(snapshot_workdir=True))",
                code=1,
            )

    if args.sha2 is None:
        n2 = hist[-1]
        if n2.tree_sha is None:
            n2_fallback = next((n for n in reversed(hist) if n.tree_sha is not None), None)
            if n2_fallback is None:
                _die(
                    f"no workspace snapshots recorded for {a.name!r} "
                    f"(enable AgentProfile(snapshot_workdir=True))",
                    code=1,
                )
            n2 = n2_fallback
    else:
        n2 = _resolve_node(a, args.sha2)
        if n2.tree_sha is None:
            _die(
                f"no workspace snapshot recorded at {n2.sha[:8]} "
                f"(enable AgentProfile(snapshot_workdir=True))",
                code=1,
            )

    assert n1.tree_sha is not None and n2.tree_sha is not None
    tree1 = g.store.read_tree(n1.tree_sha)
    tree2 = g.store.read_tree(n2.tree_sha)
    filters = [*args.paths, *extra_paths]

    all_paths = sorted(set(tree1) | set(tree2))
    diffs: list[dict[str, Any]] = []

    for rel in all_paths:
        if not _path_matches_filters(rel, filters):
            continue
        s1 = tree1.get(rel)
        s2 = tree2.get(rel)
        if s1 == s2:
            continue
        b1 = g.store.get_bytes(s1) if s1 is not None else b""
        b2 = g.store.get_bytes(s2) if s2 is not None else b""
        status = "added" if s1 is None else ("deleted" if s2 is None else "modified")
        if _is_binary(b1) or _is_binary(b2):
            diffs.append(
                {
                    "path": rel,
                    "status": status,
                    "binary": True,
                    "added": 0,
                    "removed": 0,
                    "diff": f"Binary files a/{rel} and b/{rel} differ\n",
                }
            )
            continue

        lines1 = b1.decode("utf-8").splitlines(keepends=True)
        lines2 = b2.decode("utf-8").splitlines(keepends=True)
        udiff = list(
            difflib.unified_diff(
                lines1,
                lines2,
                fromfile=f"a/{rel}" if s1 is not None else "/dev/null",
                tofile=f"b/{rel}" if s2 is not None else "/dev/null",
            )
        )
        added = sum(1 for ln in udiff if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in udiff if ln.startswith("-") and not ln.startswith("---"))
        diffs.append(
            {
                "path": rel,
                "status": status,
                "binary": False,
                "added": added,
                "removed": removed,
                "diff": "".join(udiff),
            }
        )

    if args.json:
        _emit_json({"from": n1.sha, "to": n2.sha, "files": diffs})
        return

    if args.stat:
        for d in diffs:
            if d["binary"]:
                print(f"{d['path']}\tBin")
            else:
                print(f"{d['path']}\t+{d['added']} -{d['removed']}")
        return

    for d in diffs:
        sys.stdout.write(d["diff"])


def _cmd_grep(g: Graph, args: argparse.Namespace) -> None:
    valid_sources = {"messages", "kv", "files"}
    sources = (
        {s.strip().lower() for s in args.sources.split(",") if s.strip()}
        if args.sources
        else set(valid_sources)
    )
    bad = sources - valid_sources
    if bad:
        _die(
            f"invalid --in source(s): {', '.join(sorted(bad))} (valid: messages, kv, files)", code=2
        )

    flags = re.IGNORECASE if args.ignore_case else 0
    raw_pat = re.escape(args.pattern) if args.fixed_strings else args.pattern
    try:
        rx = re.compile(raw_pat, flags)
    except re.error as exc:
        _die(f"invalid regex {args.pattern!r}: {exc}", code=2)

    if args.agent:
        target_agent = _resolve_agent(g, args.agent)
        agents = [target_agent]
        agent_id_filter: str | None = target_agent.id
    else:
        agents = g.agents()
        agent_id_filter = None

    matches: list[dict[str, Any]] = []
    max_matches = args.max if args.max > 0 else None
    total_found = 0

    def record(source: str, agent_name: str | None, location: str, line: str) -> None:
        nonlocal total_found
        total_found += 1
        if max_matches is None or len(matches) < max_matches:
            matches.append(
                {
                    "source": source,
                    "agent": agent_name,
                    "location": location,
                    "line": line,
                }
            )

    def scan_message(agent_name: str, loc: str, m: Message) -> None:
        for ln in m.text.splitlines():
            if rx.search(ln):
                record("messages", agent_name, loc, ln)
        for tc in m.all_tool_calls:
            label = f"[{tc.get('name')}] ({tc.get('id')})"
            for idx, ln in enumerate(_call_input(tc).splitlines() or [""]):
                if rx.search(ln) or (idx == 0 and rx.search(label)):
                    record("messages", agent_name, loc, f"{label} {ln}")
        if (info := _result_info(m)) and rx.search(info):
            record("messages", agent_name, loc, info)

    if "messages" in sources:
        for a in agents:
            if args.all_history:
                seen_shas: set[str] = set()
                head_sha = a.head.sha
                for node in a.history:
                    for idx, msha in enumerate(node.message_shas):
                        if msha in seen_shas:
                            continue
                        seen_shas.add(msha)
                        m = Message.from_obj(msha, g.store.get_obj(msha))
                        loc = (
                            f"msg[{idx}]" if node.sha == head_sha else f"msg[{idx}@{node.sha[:8]}]"
                        )
                        scan_message(a.name, loc, m)
            else:
                for idx, m in enumerate(a.messages()):
                    scan_message(a.name, f"msg[{idx}]", m)

    if "kv" in sources:
        for e in g.list():
            if agent_id_filter is not None and e.get("author") != agent_id_filter:
                continue
            key = str(e.get("key", ""))
            val = str(e.get("value", ""))
            lines = val.splitlines() or [""]
            matched_val = False
            for ln in lines:
                if rx.search(ln):
                    matched_val = True
                    record("kv", None, key, ln)
            if not matched_val and rx.search(key):
                record("kv", None, key, _single_line(val, PREVIEW_CHARS))

    if "files" in sources:
        seen_blobs: set[tuple[str, str]] = set()
        seen_paths: set[Path] = set()
        for a in agents:
            head = a.head
            if head.tree_sha is not None:
                tree = g.store.read_tree(head.tree_sha)
                for rel in sorted(tree):
                    blob_sha = tree[rel]
                    if (rel, blob_sha) in seen_blobs:
                        continue
                    seen_blobs.add((rel, blob_sha))
                    raw = g.store.get_bytes(blob_sha)
                    if _is_binary(raw):
                        continue
                    for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), start=1):
                        if rx.search(ln):
                            record("files", a.name, f"{rel}:{lineno}", ln)
            elif a.workdir.is_dir():
                for rel, p in _iter_workdir_files(a.workdir):
                    rp = p.resolve()
                    if rp in seen_paths:
                        continue
                    seen_paths.add(rp)
                    try:
                        raw = p.read_bytes()
                    except OSError:
                        continue
                    if _is_binary(raw):
                        continue
                    for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), start=1):
                        if rx.search(ln):
                            record("files", a.name, f"{rel}:{lineno}", ln)

    truncated = total_found > len(matches)

    if args.json:
        _emit_json(matches)
        if truncated:
            print(
                f"[... {total_found - len(matches)} more matches omitted; pass --max 0 for all ...]",
                file=sys.stderr,
            )
        sys.exit(0 if total_found > 0 else 1)

    for m in matches:
        line_out = _single_line(m["line"], PREVIEW_CHARS)
        if m["source"] == "kv":
            print(f"kv:{m['location']}: {line_out}")
        elif m["source"] == "files":
            print(f"{m['agent']}:file:{m['location']}: {line_out}")
        else:
            print(f"{m['agent']}:{m['location']}: {line_out}")

    if truncated:
        print(
            f"[... {total_found - len(matches)} more matches omitted; pass --max 0 for all ...]",
            file=sys.stderr,
        )

    sys.exit(0 if total_found > 0 else 1)


def _cmd_offline(g: Graph, args: argparse.Namespace) -> None:
    cmd = args.subcmd
    if cmd == "append":
        node = _resolve_agent(g, args.agent).append(
            args.command,
            sys.stdin.read(),
            tool=args.tool,
            input=args.input,
            call_id=args.call_id,
            assistant=args.assistant,
            exit_code=args.exit_code,
            cwd=args.cwd,
            outcome=args.outcome,
            snapshot_workdir=args.snapshot_workdir,
            source_id=args.source_id,
            gaps=args.gap,
        )
        print(json.dumps({"sha": node.sha}) if args.json else node.sha)
    elif cmd == "checkpoint":
        if args.action == "show":
            data = g.get_checkpoint(args.ref)
            print(json.dumps(data, indent=None if args.json else 2))
            return
        sha = g.checkpoint(include_external=args.include_external)
        print(json.dumps({"sha": sha}) if args.json else sha)
    elif cmd == "checkpoints":
        rows = g.checkpoints()
        if args.json:
            print(json.dumps(rows))
        else:
            print("SHA\tEVENT_SEQ\tCREATED_AT")
            for row in rows:
                print(f"{row['sha']}\t{row['event_seq']}\t{row['created_at']}")
    elif cmd == "workspaces":
        groups = g.workspaces()
        if args.json:
            print(json.dumps({str(path): ids for path, ids in groups.items()}))
        else:
            print("WORKDIR\tAGENTS\tHEAD_TREE")
            for path, ids in groups.items():
                agents = [g.agent(aid) for aid in ids]
                trees = {agent.head.tree_sha for agent in agents}
                tree = trees.pop() if len(trees) == 1 else "mixed"
                print(f"{path}\t{', '.join(a.name for a in agents)}\t{tree or '-'}")
    elif cmd == "fork":
        branch = g.fork(at=args.at, into=args.into)
        print(json.dumps({"dir": str(branch.dir)}) if args.json else branch.dir)
    elif cmd == "fork-agent":
        agent = _resolve_agent(g, args.agent)
        node = _resolve_node(agent, args.at)
        child = agent.fork(
            at=node.sha,
            name=args.name,
            task=args.task,
            profile=args.profile,
            key=args.key,
            workdir=args.workdir,
            inherit_watches=args.inherit_watches,
        )
        result = {
            "id": child.id,
            "name": child.name,
            "head": child.head.sha,
            "workdir": str(child.workdir),
        }
        print(json.dumps(result) if args.json else child.id)


# ---- argparse builder & entrypoint ----


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p = argparse.ArgumentParser(
        prog="spawnflow graph",
        description="Inspect a saved graph, append results, checkpoint or fork from history.",
    )
    p.add_argument("dir", help="Path to the saved Graph directory")
    sub = p.add_subparsers(dest="subcmd", required=True)

    cp = sub.add_parser(
        "checkpoint", parents=[common], help="Capture offline, or show a checkpoint"
    )
    cp.add_argument("action", nargs="?", choices=["show"], help="Show a saved checkpoint by SHA")
    cp.add_argument("ref", nargs="?", help="Checkpoint SHA or unique prefix for show")
    cp.add_argument(
        "--include-external",
        action="append",
        default=[],
        metavar="DIR",
        help="Also capture this external workdir (repeat per root)",
    )
    sub.add_parser("checkpoints", parents=[common], help="List published checkpoints")
    sub.add_parser("workspaces", parents=[common], help="List shared workdirs and saved head trees")
    fork = sub.add_parser("fork", parents=[common], help="Restore a team into a new graph")
    fork.add_argument("--at", required=True, help="Checkpoint SHA or unique prefix")
    fork.add_argument("--into", required=True, help="New graph directory (must not exist)")
    fa = sub.add_parser("fork-agent", parents=[common], help="Branch one saved node in this graph")
    fa.add_argument("agent", help="Agent id or name")
    fa.add_argument("--at", required=True, help="Saved node SHA prefix, head, root, or <sha>~N")
    fa.add_argument("--name", help="New agent name")
    fa.add_argument("--task", help="Append this user task")
    fa.add_argument("--profile", help="Override parent profile")
    fa.add_argument("--workdir", help="New or empty workspace directory")
    fa.add_argument("--key", help="Idempotency key scoped to the parent")
    fa.add_argument("--inherit-watches", action="store_true", help="Copy parent watches")

    ap = sub.add_parser(
        "append", parents=[common], help="Record a completed tool's output from stdin"
    )
    ap.add_argument("agent", help="Agent id or name")
    kind = ap.add_mutually_exclusive_group(required=True)
    kind.add_argument("--command", help="Already executed Bash command (never run here)")
    kind.add_argument("--tool", help="Tool name; requires --input")
    ap.add_argument("--input", type=json.loads, help="Tool input as JSON")
    ap.add_argument("--call-id", help="Original tool call ID")
    ap.add_argument("--assistant", default="", help="Visible assistant text before this call")
    ap.add_argument("--exit-code", type=int, help="Observed process exit code")
    ap.add_argument("--cwd", help="Workspace-relative working directory")
    ap.add_argument(
        "--outcome", type=json.loads, help="Additional result metadata as a JSON object"
    )
    ap.add_argument("--source-id", help="Agent-scoped retry key")
    ap.add_argument("--gap", action="append", help="Reason for incomplete capture (repeatable)")
    ap.add_argument("--no-snapshot", dest="snapshot_workdir", action="store_false", default=None)

    sub.add_parser("tree", parents=[common], help="Indented tree of agents")

    ag = sub.add_parser("agents", parents=[common], help="List agents as TSV")
    ag.add_argument("--state", default=None, help="Filter by state (RUNNING, IDLE, DONE)")
    ag.add_argument("--top", action="store_true", help="Only top-level agents")

    us = sub.add_parser("usage", parents=[common], help="Token and cost usage summary")
    us.add_argument("agent", nargs="?", default=None, help="Optional agent id or name")

    kv = sub.add_parser("kv", parents=[common], help="List shared KV entries")
    kv.add_argument("prefix", nargs="?", default="", help="Optional KV prefix")
    kv.add_argument("--full", action="store_true", help="Print untruncated values")

    gt = sub.add_parser("get", parents=[common], help="Print exact value of a KV key")
    gt.add_argument("key", help="KV key")

    hi = sub.add_parser("history", parents=[common], help="Show agent node timeline")
    hi.add_argument("agent", help="Agent id or name")
    hi.add_argument("--last", type=int, default=None, help="Only show last N nodes")

    ms = sub.add_parser("messages", parents=[common], help="Inspect agent messages")
    ms.add_argument("agent", help="Agent id or name")
    ms.add_argument("--at", default=None, help="Node sha prefix, head, root, or <sha>~N")
    ms.add_argument("--last", type=int, default=None, help="Only show last N messages")
    ms.add_argument("--range", default=None, help="Original index slice A:B (or single index)")
    ms.add_argument("--role", default=None, help="Filter by role (user, assistant, tool)")
    ms.add_argument("--full", action="store_true", help="Print full message & tool text")
    ms.add_argument(
        "--reasoning",
        action="store_true",
        help="With --full, also print stored reasoning_items",
    )

    ev = sub.add_parser("events", parents=[common], help="Show durable event log")
    ev.add_argument("--after", type=int, default=0, help="Only events with seq > AFTER")
    ev.add_argument("--kind", default=None, help="Filter by event kind (comma-separated)")
    ev.add_argument("--agent", default=None, help="Filter by agent id or name")
    ev.add_argument("--last", type=int, default=None, help="Only show last N events")

    fls = sub.add_parser("files", parents=[common], help="List workspace snapshot files")
    fls.add_argument("agent", help="Agent id or name")
    fls.add_argument("--at", default=None, help="Node sha prefix, head, root, or <sha>~N")
    fls.add_argument("-l", "--long", action="store_true", help="Include file byte sizes")

    fl = sub.add_parser("file", parents=[common], help="Print file contents from snapshot")
    fl.add_argument("agent", help="Agent id or name")
    fl.add_argument("path", help="Relative path inside workspace")
    fl.add_argument("--at", default=None, help="Node sha prefix, head, root, or <sha>~N")

    df = sub.add_parser("diff", parents=[common], help="Diff workspace snapshots")
    df.add_argument("agent", help="Agent id or name")
    df.add_argument("sha1", nargs="?", default=None, help="Base ref (default: first snapshot)")
    df.add_argument("sha2", nargs="?", default=None, help="Target ref (default: head)")
    df.add_argument("paths", nargs="*", help="Optional path filters (also accepted after --)")
    df.add_argument("--stat", action="store_true", help="Print changed files and +/- counts")

    gr = sub.add_parser("grep", parents=[common], help="Search messages, KV, and workspace files")
    gr.add_argument("pattern", help="Regex pattern (or fixed string with -F)")
    gr.add_argument("--agent", default=None, help="Restrict search to one agent")
    gr.add_argument(
        "--in",
        dest="sources",
        default=None,
        help="Comma-separated subset of messages,kv,files (default: all)",
    )
    gr.add_argument("-i", "--ignore-case", action="store_true", help="Case-insensitive match")
    gr.add_argument("-F", "--fixed-strings", action="store_true", help="Match literal string")
    gr.add_argument(
        "--max",
        type=int,
        default=DEFAULT_GREP_MAX,
        help=f"Max matches to print (default: {DEFAULT_GREP_MAX}; 0 = unlimited)",
    )
    gr.add_argument(
        "--all-history",
        action="store_true",
        help="Scan unique messages across full node history (includes pre-compaction messages)",
    )

    return p


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    extra_paths: list[str] = []
    if "--" in raw:
        idx = raw.index("--")
        if "diff" in raw[:idx]:
            extra_paths = raw[idx + 1 :]
            raw = raw[:idx]

    parser = _build_parser()
    args = parser.parse_args(raw)
    cmd = args.subcmd
    if cmd == "checkpoint" and args.action == "show" and (not args.ref or args.include_external):
        parser.error("checkpoint show requires a SHA and does not accept --include-external")
    if cmd == "append" and (args.tool is not None) != (args.input is not None):
        parser.error("--tool and --input must be used together")
    writes = cmd in ("append", "fork", "fork-agent") or (cmd == "checkpoint" and not args.action)
    if cmd in ("append", "checkpoint", "checkpoints", "workspaces", "fork", "fork-agent"):
        try:
            _cmd_offline(_open_graph(args.dir, readonly=not writes), args)
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            _die(str(exc))
        return

    g = _open_graph(args.dir)
    if cmd == "tree":
        _cmd_tree(g, args)
    elif cmd == "agents":
        _cmd_agents(g, args)
    elif cmd == "usage":
        _cmd_usage(g, args)
    elif cmd == "kv":
        _cmd_kv(g, args)
    elif cmd == "get":
        _cmd_get(g, args)
    elif cmd == "history":
        _cmd_history(g, args)
    elif cmd == "messages":
        _cmd_messages(g, args)
    elif cmd == "events":
        _cmd_events(g, args)
    elif cmd == "files":
        _cmd_files(g, args)
    elif cmd == "file":
        _cmd_file(g, args)
    elif cmd == "diff":
        _cmd_diff(g, args, extra_paths)
    elif cmd == "grep":
        _cmd_grep(g, args)
