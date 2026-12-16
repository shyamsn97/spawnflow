"""Budget hook: token, USD, wall-clock, and turn caps (whole graph or subtree)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..graph import Agent, Graph, NodeState, Usage
from .base import Stop

if TYPE_CHECKING:
    from ..flow import Flow

FINAL_TURN_AT = 0.8
BUDGET_WARN_TEXT = (
    "[budget nearly spent — save your best work/findings now and run `spawnflow idle`]"
)


@dataclass
class Budget:
    """Token, dollar, wall-clock, or harness-round cap for a graph or subtree.

    `turns` counts rounds closed by `commit_step`. The Engine reserves one
    for each dispatched round, not each recorded tool batch.
    Token and dollar totals include `llm_query` charged to the
    agents in scope; a whole-graph budget also includes unattributed usage.
    """

    tokens: int | None = None
    usd: float | None = None
    seconds: float | None = None
    turns: int | None = None
    root: Agent | str | None = None
    _warned: set[str] = field(default_factory=set, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("tokens", "usd", "seconds", "turns"):
            val = getattr(self, name)
            if val is not None and val <= 0:
                raise ValueError(f"Budget.{name} must be positive")

    def _root_id(self) -> str | None:
        if self.root is None:
            return None
        return self.root.id if isinstance(self.root, Agent) else str(self.root)

    def _scope(self, g: Graph) -> list[Agent]:
        rid = self._root_id()
        if rid is None:
            return g.agents()
        return g.agent(rid).subtree()

    def _in_scope(self, agent: Agent) -> bool:
        rid = self._root_id()
        if rid is None:
            return True
        cur: str | None = agent.id
        while cur is not None:
            if cur == rid:
                return True
            cur = agent.graph._get_agent_data(cur).get("parent_id")
        return False

    def _elapsed(self, flow: Flow, g: Graph) -> float:
        rid = self._root_id()
        if rid is None:
            return flow.elapsed(g)
        return max(0.0, time.time() - g.agent(rid).created_at)

    def _usage(self, g: Graph) -> Usage:
        if self._root_id() is None:
            return g.usage()
        return g.usage(self._scope(g))

    def _turn_count(self, flow: Flow, g: Graph) -> int:
        # Only the Engine sees outstanding assignments. Offline callers see
        # committed rounds, and a subtree never pays for siblings' leases.
        reserved = getattr(flow, "in_flight_turns", ())
        return sum(agent.turns + (agent.id in reserved) for agent in self._scope(g))

    def spent(self, flow: Flow, g: Graph) -> bool:
        u = self._usage(g)
        if self.tokens is not None and u.total_tokens >= self.tokens:
            return True
        if self.usd is not None and u.cost_usd >= self.usd:
            return True
        if self.turns is not None and self._turn_count(flow, g) >= self.turns:
            return True
        return self.seconds is not None and self._elapsed(flow, g) >= self.seconds

    def nearly_spent(self, flow: Flow, g: Graph) -> bool:
        if self.spent(flow, g):
            return True
        if self.seconds is not None and self._elapsed(flow, g) >= FINAL_TURN_AT * self.seconds:
            return True
        return self.turns is not None and self._turn_count(flow, g) + 1 >= self.turns

    # ---- Hook seams ----

    def start(self, flow: Flow, g: Graph) -> None:
        if self.seconds is not None:
            elapsed = self._elapsed(flow, g)
            warn_delay = max(0.0, FINAL_TURN_AT * self.seconds - elapsed)
            stop_delay = max(0.0, self.seconds - elapsed)
            flow.call_later(g, warn_delay, lambda: None)
            flow.call_later(g, stop_delay, lambda: self._time_up(flow, g))

    def before_step(self, flow: Flow, agent: Agent) -> str | Stop | None:
        if not self._in_scope(agent):
            return None
        # A turn limit stops the next round. Token and dollar spend is known
        # only after a round returns, so those caps allow one wrap-up round.
        if self.turns is not None and self._turn_count(flow, agent.graph) >= self.turns:
            return Stop("budget spent")
        if agent.id in self._warned:
            return Stop("budget spent")
        if self.nearly_spent(flow, agent.graph):
            self._warned.add(agent.id)
            return BUDGET_WARN_TEXT
        return None

    def before_launch(self, flow: Flow, parent: Agent, task: str, profile: str) -> str | None:
        if not self._in_scope(parent):
            return None
        if self.spent(flow, parent.graph):
            return "spawn refused: budget spent"
        return None

    async def _time_up(self, flow: Flow, g: Graph) -> None:
        if not flow.has_hook(g, self):
            return
        for a in self._scope(g):
            if a.state == NodeState.RUNNING:
                await flow.stop(g, a, reason="time budget spent", subtree=False)
