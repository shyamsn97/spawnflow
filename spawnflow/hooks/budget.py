"""Budget hook: token, USD, wall-clock, and turn caps (whole graph or subtree)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..graph import Agent, Graph, NodeState
from .base import Stop

if TYPE_CHECKING:
    from ..flow import Flow

FINAL_TURN_AT = 0.8
BUDGET_WARN_TEXT = (
    "[budget nearly spent — save your best work/findings now and run `spawnflow idle`]"
)


@dataclass
class Budget:
    """Token / USD / wall-clock / turn cap enforced as a Hook (whole graph or subtree)."""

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

    def spent(self, flow: Flow, g: Graph) -> bool:
        scope = self._scope(g)
        u = g.usage(scope)
        if self.tokens is not None and u.total_tokens >= self.tokens:
            return True
        if self.usd is not None and u.cost_usd >= self.usd:
            return True
        if self.turns is not None:
            steps = sum(a.steps for a in scope)
            if steps >= self.turns:
                return True
        return self.seconds is not None and self._elapsed(flow, g) >= self.seconds

    def nearly_spent(self, flow: Flow, g: Graph) -> bool:
        if self.spent(flow, g):
            return True
        if self.seconds is not None and self._elapsed(flow, g) >= FINAL_TURN_AT * self.seconds:
            return True
        if self.turns is not None:
            scope = self._scope(g)
            steps = sum(a.steps for a in scope)
            if steps + 1 >= self.turns:
                return True
        return False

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
