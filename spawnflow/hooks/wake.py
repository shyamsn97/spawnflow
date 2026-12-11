"""Wake hooks: `WatchWake`, `AutoResume`, `CadenceWake`."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..graph import Agent, Event, Graph, NodeState

if TYPE_CHECKING:
    from ..flow import Flow


@dataclass
class AutoResume:
    """Agent Teams continuous mode: re-wake `IDLE` agents until `DONE` or stopped by Budget.

    Includes a fast-turn breaker (default: 20 consecutive turns under 20s stops auto-resuming
    a wedged agent; set `max_fast_turns=0` to disable).
    """

    prompt: str = (
        "[auto-resume: keep improving your solution; check `spawnflow list` for peers' findings]"
    )
    profiles: tuple[str, ...] | None = None
    max_fast_turns: int = 20
    fast_turn_seconds: float = 20.0
    _last_wake: dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    _fast_streak: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def after_event(self, flow: Flow, event: Event) -> None:
        if event.kind != "state" or event.agent_id is None:
            return
        if event.data.get("state") != str(NodeState.IDLE):
            return
        # Never reopen agents explicitly stopped by Budget / flow.stop()
        if event.data.get("reason") not in ("idle", "turn_done", "no_bash_limit"):
            return
        g = flow.graph_for(event)
        if g is None:
            return
        agent = g.agent(event.agent_id)
        if agent.state != NodeState.IDLE:
            return
        if self.profiles is not None and agent.profile not in self.profiles:
            return
        now = time.monotonic()
        if self.max_fast_turns > 0 and agent.id in self._last_wake:
            if (now - self._last_wake[agent.id]) < self.fast_turn_seconds:
                streak = self._fast_streak.get(agent.id, 0) + 1
                self._fast_streak[agent.id] = streak
                if streak >= self.max_fast_turns:
                    return
            else:
                self._fast_streak[agent.id] = 0
        self._last_wake[agent.id] = now
        agent.inject(self.prompt, reason="auto_resume")


@dataclass
class WatchWake:
    """Wake `IDLE` agents watching a KV prefix on `Event(kind='put')`, with optional `min_gap` cooldown."""

    min_gap: float = 0.0
    _last_wake: dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    _pending: dict[str, set[str]] = field(default_factory=dict, repr=False, compare=False)

    def after_event(self, flow: Flow, event: Event) -> None:
        if event.kind != "put":
            return
        g = flow.graph_for(event)
        if g is None:
            return
        key = str(event.data.get("key", ""))
        value = str(event.data.get("value", ""))
        author = event.agent_id
        now = time.monotonic()

        for agent in g.watchers_for(key, value, author=author):
            if agent.state == NodeState.DONE:
                continue
            last = self._last_wake.get(agent.id, 0.0)
            wait = self.min_gap - (now - last)
            if wait <= 0:
                self._wake_agent(agent, key, now)
            else:
                first_pending = agent.id not in self._pending
                self._pending.setdefault(agent.id, set()).add(key)
                if first_pending:
                    flow.call_later(
                        g,
                        wait,
                        lambda aid=agent.id, graph=g: self._flush(graph, aid),
                    )

    def _wake_agent(self, agent: Agent, key: str, now: float) -> None:
        self._last_wake[agent.id] = now
        prefix = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
        hint = f"spawnflow list {prefix}".strip()
        agent.inject(f"[watch: updated {key} — run `{hint}`]", reason="watch_wake")

    def _flush(self, g: Graph, agent_id: str) -> None:
        keys = self._pending.pop(agent_id, None)
        if not keys:
            return
        agent = g.agent(agent_id)
        if agent.state == NodeState.DONE:
            return
        self._last_wake[agent_id] = time.monotonic()
        sample = sorted(keys)
        label = sample[0] if len(sample) == 1 else f"{len(sample)} keys ({sample[0]}, ...)"
        agent.inject(f"[watch: updated {label} — run `spawnflow list`]", reason="watch_wake")


@dataclass
class CadenceWake:
    """Legion-style periodic wake for `IDLE` agents in specific profiles."""

    profiles: dict[str, float]
    prompt: str = (
        "[cadence check — review `spawnflow list` / `spawnflow status` and take action if needed]"
    )

    def start(self, flow: Flow, g: Graph) -> None:
        for profile, interval_s in self.profiles.items():
            if interval_s <= 0:
                raise ValueError(f"CadenceWake interval for {profile!r} must be positive")
            self._schedule(flow, g, profile, interval_s)

    def _schedule(self, flow: Flow, g: Graph, profile: str, interval_s: float) -> None:
        def _tick() -> None:
            if not flow.has_hook(g, self):
                return
            for a in g.agents(state=NodeState.IDLE):
                if a.profile == profile:
                    a.inject(self.prompt, reason="cadence")
            self._schedule(flow, g, profile, interval_s)

        flow.call_later(g, interval_s, _tick)
