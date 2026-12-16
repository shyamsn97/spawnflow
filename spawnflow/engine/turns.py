"""Translate between leased turns and durable graph operations."""

from __future__ import annotations

import json

from ..graph import NodeState, Usage, _store_message
from ..graph.store import _atomic_write
from .scheduler import Lease


def recover(graph):
    """A process crash can split head and event writes. Never replay unknown work."""
    for marker in (graph.dir / ".attempts").glob("*.pending"):
        agent = graph.agent(marker.read_text())
        head = agent.head
        if head.meta.get("attempt_id") == marker.stem:
            if not any(e.kind == "step" and e.sha == head.sha for e in graph.events()):
                raise RuntimeError(f"missing commit event for {marker.stem}; reconcile {agent.id}")
        elif agent.state == NodeState.RUNNING:
            agent.set_idle(reason=f"interrupted turn {marker.stem}; verify before resuming")
        marker.unlink()


def receipt(graph, key):
    """Cold lookup for an acknowledgement lost after a durable commit."""
    for event in reversed(graph.events()):
        if event.kind == "step" and event.data.get("attempt_id") == key:
            node = graph.store.get_obj(event.sha)
            if node.get("meta", {}).get("attempt_id") == key:
                return {"ok": True, "sha": event.sha, "state": node["state"]}
    raise RuntimeError("stale lease")


def assignment(lease: Lease) -> dict:
    run, a = lease.run, lease.agent
    g = run.graph
    profile = run.profiles.get(a.profile, {})
    meta = a.meta
    parent = meta.get("forked_from")
    if a._data().get("restored"):
        # A live parent session may already be ahead of the selected snapshot.
        parent = None
        meta["_spawnflow_restored"] = True
    meter = [f"turn {a.turns + 1}", f"{a.usage.total_tokens:,} tok"]
    for watch in a.watches:
        if unread := g.unread_count(a.id, watch.prefix):
            meter.append(f"{watch.prefix or 'kv'}: {unread} new")
    if children := a.children():
        running = sum(child.state == NodeState.RUNNING for child in children)
        meter.append(f"children: {running} running, {len(children) - running} idle")
    lease.marker = g.dir / ".attempts" / f"{lease.id}.pending"
    _atomic_write(lease.marker, a.id.encode())
    return {
        "url": run.owner.url,
        "run_id": run.key,
        "lease_id": lease.id,
        "ttl": run.ttl,
        "agent_id": a.id,
        "name": a.name,
        "profile": a.profile,
        "harness": profile.get("harness") or a.meta.get("harness") or run.default or a.profile,
        "workdir": str(a.workdir),
        "graph_dir": str(g.dir),
        "bin_dir": str(run.owner.bin_dir),
        "system": profile.get("system", ""),
        "guidance": profile.get("guidance"),
        "skills": profile.get("skills", []),
        "meter": f"[{' | '.join(meter)}]",
        "messages": [m.as_obj() for m in a.messages()],
        "meta": meta,
        "parent_meta": g.agent(parent).meta if parent else {},
    }


def record(lease: Lease, body: dict) -> str:
    a = lease.agent
    calls = body.get("calls")
    if calls is not None:
        ids = [call["id"] for call in calls]
        work = {"calls": calls, "source_id": f"{lease.id}:{json.dumps(ids)}"}
    else:
        work = {"command": body["command"], "output": body.get("output", "")}
    node = a.append(
        **work,
        assistant=body.get("assistant", ""),
        snapshot_workdir=lease.run.snapshot(a.profile, body.get("snapshot")),
        gaps=body.get("gaps"),
    )
    lease.recorded = True
    return node.sha


def commit(lease: Lease, body: dict) -> dict:
    a, g = lease.agent, lease.run.graph
    usage = Usage.from_dict(body.get("usage"))
    messages = body.get("messages") or [
        {"role": "assistant", "text": body.get("text", ""), "usage": usage.as_dict()}
    ]
    shas = [
        _store_message(
            g.store,
            msg["role"],
            msg.get("text", ""),
            tool_calls=msg.get("tool_calls"),
            call_id=msg.get("call_id"),
            outcome=msg.get("outcome"),
            reasoning_items=msg.get("reasoning_items"),
            usage=Usage.from_dict(msg["usage"]) if msg.get("usage") else None,
        )
        for msg in messages
    ]
    tree = g.store.snapshot_dir(a.workdir) if lease.run.snapshot(a.profile) else None
    new_mail = g._inject_count.get(a.id, 0) != lease.injections
    node = a.commit_step(
        shas,
        base_msg_count=len(a.head.message_shas) if lease.recorded else lease.base,
        wants_idle=(lease.idle or body.get("wants_idle", False)) and not new_mail,
        wants_done=lease.done or body.get("wants_done", False),
        idle_reason=body.get("idle_reason", "idle"),
        usage=usage,
        tree_sha=tree,
        event_data={**body.get("event_data", {}), "attempt_id": lease.id},
        attempt_id=lease.id,
        gaps=body.get("gaps"),
    )
    return {"ok": True, "sha": node.sha, "state": str(node.state)}


def apply(lease: Lease, action: str, body: dict) -> dict:
    run, a = lease.run, lease.agent
    scheduler = run.scheduler
    if action == "commit":
        result = commit(lease, body)
        scheduler.release(lease)
        run.wake()
        return result
    if action == "heartbeat":
        scheduler.renew(lease)
    elif action == "error":
        scheduler.release(lease, error=body["error"])
        run.finish(body["error"])
    elif action == "event":
        run.graph._emit(body["kind"], agent_id=a.id, data=body["data"], ephemeral=True)
    elif action == "node":
        return {"sha": record(lease, body)}
    elif action == "meta":
        a.tag(**body)
    elif action == "strip_reasoning":
        a.strip_reasoning()
        return {"messages": [m.as_obj() for m in a.messages()]}
    else:
        raise KeyError(action)
    return {"ok": True}
