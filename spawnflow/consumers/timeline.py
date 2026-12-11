"""Chronological timeline extraction for a saved `spawnflow.Graph`."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import Agent, Event, Graph, Node, NodeState


@dataclass(frozen=True)
class TimelineEntry:
    """One `Node` in chronological order across the whole `Graph`."""

    index: int
    node: Node
    agent_id: str
    agent_name: str
    profile: str
    kind: str
    summary: str
    ts: float
    elapsed: float

    @property
    def title(self) -> str:
        return f"{self.agent_name} · {self.kind}"


def node_kind(node: Node) -> str:
    """Classify a `Node` into one of the visual kinds: agent, fork, message, step, idle, done."""
    op = node.op
    if op == "spawn":
        return "agent"
    if op == "fork":
        return "fork"
    if op == "done" or node.state == NodeState.DONE:
        return "done"
    if op == "idle" or (op == "step" and node.state == NodeState.IDLE):
        return "idle"
    if op in ("send", "watch_wake", "cadence", "auto_resume", "inject", "hook"):
        return "message"
    return "step"


def _clip(text: str, limit: int = 80) -> str:
    one = " ".join(text.split())
    return one[: limit - 1] + "…" if len(one) > limit else one


def _summarize(g: Graph, agent: Agent, node: Node, kind: str) -> str:
    if kind in ("agent", "fork"):
        return _clip(f"{kind} {agent.name} ({agent.profile})")
    if kind == "done":
        return "done"
    if kind == "idle":
        reason = node.meta.get("reason") or "idle"
        return _clip(f"idle ({reason})")
    if node.message_shas:
        try:
            obj = g.store.get_obj(node.message_shas[-1])
            tcs = obj.get("tool_calls") or ()
            if tcs:
                return _clip(str(tcs[0].get("command", "")))
            return _clip(str(obj.get("text", "")))
        except Exception:  # noqa: BLE001
            pass
    return node.op


def _own_nodes(agent: Agent) -> list[Node]:
    """Return nodes created by `agent` itself, excluding inherited prefix nodes before a `fork`."""
    nodes = agent.nodes
    fork_idx = -1
    for i, node in enumerate(nodes):
        if node.op == "fork":
            fork_idx = i
    return nodes[fork_idx:] if fork_idx >= 0 else nodes


def timeline(g: Graph) -> list[TimelineEntry]:
    """Return every `Node` across all agents in chronological order."""
    raw: list[tuple[float, int, Agent, Node]] = []
    order = 0
    for agent in g.agents():
        for node in _own_nodes(agent):
            raw.append((node.ts, order, agent, node))
            order += 1
    raw.sort(key=lambda r: (r[0], r[1]))
    start_ts = raw[0][0] if raw else 0.0
    entries: list[TimelineEntry] = []
    for idx, (ts, _ord, agent, node) in enumerate(raw):
        k = node_kind(node)
        entries.append(
            TimelineEntry(
                index=idx,
                node=node,
                agent_id=agent.id,
                agent_name=agent.name,
                profile=agent.profile,
                kind=k,
                summary=_summarize(g, agent, node, k),
                ts=ts,
                elapsed=max(0.0, ts - start_ts),
            )
        )
    return entries


def kv_events(g: Graph) -> list[Event]:
    """Return all durable `put` events on `g` in sequence order."""
    return [ev for ev in g.events() if ev.kind == "put"]
