"""Questions about a graph that only read it: usage, unseen results, readiness, workspace snapshots."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, Any

from rlmflow.graph.nodes import DONE, RETURN, AgentRoot, LLMUsage, Node

if TYPE_CHECKING:
    from rlmflow.graph.graph import Graph


def unseen_results(g: Graph, run: AgentRoot) -> list[tuple[AgentRoot, Node]]:
    """``(child, final node)`` for each finished child run whose result reached no node yet."""
    found = []
    for child in run.children():
        if child.status() == "done":
            final = child.last_turn()
            if final is not None and not g.edges(kind=RETURN, source=final.id):
                found.append((child, final))
    return found


def has_work(g: Graph, run: AgentRoot) -> bool:
    """Whether the graph holds something for ``run`` to do.

    A running run has work. So does an idle one whose finished children's
    results reached no node yet: they don't change its status until they are
    attached.
    """
    status = run.status()
    if status == "running":
        return True
    if status == "idle":
        return all(node.state == DONE for node in run.nodes()) and bool(unseen_results(g, run))
    return False


def ready_runs(g: Graph, busy: Collection[str] = ()) -> list[AgentRoot]:
    """Runs with work whose ids are not in ``busy`` (already taking a step)."""
    return [run for run in g.agent_roots() if run.id not in busy and has_work(g, run)]


def usage(g: Graph, runs: Iterable[AgentRoot] | None = None) -> LLMUsage:
    """Model usage recorded on ``runs``' own nodes, or anywhere in the graph."""
    roots = list(g.agent_roots()) if runs is None else list(runs)
    total = LLMUsage()
    for root in roots:
        if root.id in g._chains:
            for node in g._chains[root.id]:
                if node.data.get("usage"):
                    total += LLMUsage.of(node.data["usage"])
                if node.data.get("cost_usd"):
                    total.cost_usd += float(node.data["cost_usd"])
        elif (summary := g._summaries.get(root.id)) is not None and summary.usage is not None:
            total += summary.usage
    return total


def turn_counts(g: Graph, runs: Iterable[AgentRoot] | None = None) -> tuple[int, int]:
    """Count ``(usage_turns, cost_turns)`` across ``runs`` without loading unloaded chains."""
    roots = list(g.agent_roots()) if runs is None else list(runs)
    usage_turns = 0
    cost_turns = 0
    for root in roots:
        if root.id in g._chains:
            for node in g._chains[root.id]:
                if node.data.get("usage"):
                    usage_turns += 1
                if node.data.get("cost_usd"):
                    cost_turns += 1
        elif (summary := g._summaries.get(root.id)) is not None:
            usage_turns += summary.usage_turns
            cost_turns += summary.cost_turns
    return usage_turns, cost_turns


def last_workspace(nodes: Iterable[Node]) -> Any:
    """The latest workspace snapshot among ``nodes``, if any has one."""
    return next((node.workspace for node in reversed(list(nodes)) if node.workspace), None)


__all__ = ["has_work", "last_workspace", "ready_runs", "turn_counts", "unseen_results", "usage"]
