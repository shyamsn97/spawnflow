"""Topology limit hooks: `MaxDepth`, `MaxChildren`, `MaxAlive`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..graph import Agent

if TYPE_CHECKING:
    from ..flow import Flow


@dataclass(frozen=True)
class MaxDepth:
    """Refuse `spawnflow spawn` when parent depth >= `limit`."""

    limit: int

    def before_launch(self, flow: Flow, parent: Agent, task: str, profile: str) -> str | None:
        if parent.depth() >= self.limit:
            return f"spawn refused: max depth {self.limit} reached"
        return None


@dataclass(frozen=True)
class MaxChildren:
    """Refuse `spawnflow spawn` when a parent already has `limit` direct children."""

    limit: int

    def before_launch(self, flow: Flow, parent: Agent, task: str, profile: str) -> str | None:
        if len(parent.children()) >= self.limit:
            return f"spawn refused: {parent.name} already has {self.limit} children"
        return None


@dataclass(frozen=True)
class MaxAlive:
    """Refuse `spawnflow spawn` when total agents in `Graph` >= `limit`."""

    limit: int

    def before_launch(self, flow: Flow, parent: Agent, task: str, profile: str) -> str | None:
        if len(parent.graph.agents()) >= self.limit:
            return f"spawn refused: max {self.limit} agents in graph"
        return None
