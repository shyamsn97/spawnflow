"""Map host callbacks to existing graph operations. Only the pinned controller enters here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..cli import CLAUDE_DELEGATION_TOOLS
from ..graph import NodeState, Usage, _store_message
from ..harness.native import outcome, output_text


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _reply(agent, node=None):
    return {"agent_id": agent.id, "sha": (node or agent.head).sha}


def _receipts(run, agent):
    """Cold rebuild once per actor. Store the receipt on the observation, not in a second log."""
    if agent.id not in run.hook_receipts:
        index = {}
        for node in agent.history:
            if node.agent_id != agent.id or not node.meta.get("source_id", "").startswith(
                "claude:"
            ):
                continue
            for sha in reversed(node.message_shas):
                msg = run.graph.store.get_obj(sha)
                if msg["role"] != "tool":
                    break
                for kind, digest in msg.get("outcome", {}).get("hook_receipts", {}).items():
                    index[kind, msg["call_id"]] = digest, _reply(agent, node)
        for kind, item in agent.meta.get("last_hooks", {}).items():
            index[kind, item["id"]] = item["digest"], item["reply"]
        run.hook_receipts[agent.id] = index
    return run.hook_receipts[agent.id]


def _host_usage(raw):
    """Keep provider usage when a hook reports it. Never estimate a missing cost."""
    if not isinstance(raw, dict):
        return None
    try:
        if any(key in raw for key in ("in", "out", "cached", "usd")):
            usage = Usage.from_dict(raw)
        else:
            usage = Usage(
                input_tokens=int(raw.get("input_tokens") or 0),
                output_tokens=int(raw.get("output_tokens") or 0),
                cached_tokens=int(
                    raw.get("cache_read_input_tokens") or raw.get("cached_tokens") or 0
                ),
                cost_usd=float(raw.get("total_cost_usd") or raw.get("cost_usd") or 0.0),
            )
    except (TypeError, ValueError):
        return None
    if not (usage.input_tokens or usage.output_tokens or usage.cached_tokens or usage.cost_usd):
        return None
    return usage


def _finish(run, agent, text, gaps=(), usage=None):
    pending = agent.meta.get("pending_calls") or {}
    reasons = list(gaps)
    if pending:
        reasons.append(f"incomplete native batch: {', '.join(pending)}")
    store = run.graph.store
    shas = [_store_message(store, "assistant", text)] if text else []
    node = agent.commit_step(
        shas,
        base_msg_count=len(agent.head.message_shas),
        tree_sha=store.snapshot_dir(agent.workdir)
        if not reasons and run.snapshot(agent.profile)
        else None,
        wants_idle=True,
        gaps=reasons,
        usage=usage,
    )
    if pending:
        agent.tag(pending_calls={})
    return node


def interrupt(run):
    for agent in run.graph.agents():
        if agent.meta.get("host_owned") and agent.meta.get("pending_calls"):
            _finish(run, agent, "", ["host detached during tool execution"])


def _tool(run, agent, event):
    cid, name, args = event.get("tool_use_id"), event.get("tool_name"), event.get("tool_input")
    if not isinstance(cid, str) or not cid or not name or not isinstance(args, dict):
        _finish(run, agent, "", ["missing tool ID, name or arguments"])
        raise ValueError("missing tool ID, name or arguments")
    call = {"id": cid, "name": "bash" if name == "Bash" else name, "input": args}
    kind = event["hook_event_name"]
    pending = dict(agent.meta.get("pending_calls") or {})
    if kind == "PreToolUse":
        if cid in pending:
            if any(pending[cid][k] != v for k, v in call.items()):
                raise ValueError("conflicting tool declaration")
        else:
            agent.tag(pending_calls={**pending, cid: {**call, "pre": _digest(event)}})
        return _reply(agent)

    failed = kind == "PostToolUseFailure"
    result = event.get("error" if failed else "tool_response")
    if result is None:
        return _reply(agent, _finish(run, agent, "", [f"missing result for {cid}"]))
    info = outcome(result if isinstance(result, dict) else {})
    info["hook_receipts"] = {"PostToolUse": _digest(event)}
    if pre := pending.get(cid, {}).get("pre"):
        info["hook_receipts"]["PreToolUse"] = pre
        call["pre"] = pre
    else:
        call["gap"] = f"missing tool start: {cid}"
    if failed:
        info.update(status="error", error=result)
    if isinstance(result, dict):
        info["result"] = result
    if call["name"] == "bash" and "exit_code" not in info and info["status"] == "ok":
        info["status"] = "unknown"
    call.update(output=output_text(result), outcome=info)
    pending[cid] = call
    if any("output" not in c for c in pending.values()):
        agent.tag(pending_calls=pending)
        return _reply(agent)
    node = agent.append(
        calls=list(pending.values()),
        gaps=[c["gap"] for c in pending.values() if "gap" in c],
        source_id="claude:" + _digest(list(pending)),
        snapshot_workdir=run.snapshot(agent.profile),
    )
    agent.tag(pending_calls={})
    for done in pending.values():
        for key, digest in done["outcome"]["hook_receipts"].items():
            _receipts(run, agent)[key, done["id"]] = digest, _reply(agent, node)
    return _reply(agent, node)


async def capture(run, agent, event):
    """Ingest Claude Code hooks without opening the host's private transcript."""
    kind = event.get("hook_event_name")
    session = event.get("session_id")
    if not isinstance(session, str) or not session:
        raise ValueError("missing host session ID")
    if agent.meta.get("native_session") not in (None, session):
        raise ValueError("this graph is already bound to another session; start a new graph")
    if not agent.meta.get("native_session"):
        if kind != "UserPromptSubmit":
            raise ValueError("start capture with a user prompt")
        agent.tag(native_session=session, capture_scope="claude-hooks")

    # Observation cannot authorize a launch. Unexpected native activity is a
    # gap, never a synthetic child and never part of the controller's transcript.
    if event.get("agent_id") or kind in ("SubagentStart", "SubagentStop"):
        _finish(run, agent, "", ["native subagent outside Spawnflow"])
        raise ValueError("native delegation is unsupported; use spawnflow spawn")
    if event.get("tool_name") in CLAUDE_DELEGATION_TOOLS:
        if kind == "PostToolUse":
            _finish(run, agent, "", ["native delegation outside Spawnflow"])
        raise ValueError("use spawnflow spawn or spawnflow send instead")

    if event.get("cwd") and not Path(event["cwd"]).resolve().is_relative_to(agent.workdir):
        _finish(run, agent, "", ["native workspace changed"])
        raise ValueError("native workspace is outside the pinned directory")

    # Host call IDs are session-unique. Never use command text as an identity.
    identity = event.get("tool_use_id") or event.get("prompt_id")
    if kind == "PostToolUseFailure":
        kind = "PostToolUse"
    key = (kind, identity)
    receipts = _receipts(run, agent)
    if identity and key in receipts:
        digest, reply = receipts[key]
        if digest != _digest(event):
            raise ValueError("conflicting hook delivery")
        return reply

    if kind == "UserPromptSubmit":
        prompt = event.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("missing user prompt")
        if agent.meta.get("pending_calls"):
            _finish(run, agent, "", ["next prompt arrived during execution"])
        if len(agent.head.message_shas) == 1 and agent.messages()[0].text == "External session":
            agent.replace(0, prompt)
        else:
            agent.inject(prompt, state=NodeState.IDLE)
        reply = _reply(agent)
    elif kind in ("PreToolUse", "PostToolUse"):
        reply = _tool(run, agent, event)
    elif kind == "Stop":
        reply = _reply(
            agent,
            _finish(
                run,
                agent,
                event.get("last_assistant_message") or "",
                usage=_host_usage(event.get("usage")),
            ),
        )
    else:
        raise ValueError(f"unsupported hook: {kind}")
    if identity:
        digest = _digest(event)
        receipts[key] = (digest, reply)
        if kind in ("UserPromptSubmit", "Stop"):
            item = {"id": identity, "digest": digest, "reply": reply}
            agent.tag(last_hooks={**agent.meta.get("last_hooks", {}), kind: item})
    return reply
