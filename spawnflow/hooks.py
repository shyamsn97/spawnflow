"""Active execution hooks: policies that drive/gate `Flow.stream(g)`."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .graph import Agent, Event, Graph, Message, NodeState

if TYPE_CHECKING:
    from .flow import Flow

FINAL_TURN_AT = 0.8
BUDGET_WARN_TEXT = (
    "[budget nearly spent — save your best work/findings now and run `spawnflow idle`]"
)


@dataclass(frozen=True)
class Stop:
    """Returned from `before_step` to transition an `Agent` to `IDLE` without taking its step."""

    reason: str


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
            steps = sum(1 for a in scope for s in a.history if s.op == "step")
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
            steps = sum(1 for a in scope for s in a.history if s.op == "step")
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


@dataclass(frozen=True)
class AutoResume:
    """Agent Teams continuous mode: re-wake agents that call `spawnflow idle` until stopped by a hook/budget."""

    prompt: str = (
        "[auto-resume: keep improving your solution; check `spawnflow list` for peers' findings]"
    )
    profiles: tuple[str, ...] | None = None

    def after_event(self, flow: Flow, event: Event) -> None:
        if event.kind != "state" or event.agent_id is None:
            return
        if event.data.get("state") != str(NodeState.IDLE):
            return
        # Never reopen agents explicitly stopped by Budget / flow.stop()
        if event.data.get("reason") not in ("idle", "no_bash_limit"):
            return
        g = flow.graph_for(event)
        if g is None:
            return
        agent = g.agent(event.agent_id)
        if self.profiles is not None and agent.profile not in self.profiles:
            return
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
            if agent.state != NodeState.IDLE:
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
        if agent.state != NodeState.IDLE:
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


@dataclass
class Compact:
    """Lossless context compaction hook: summarizes older turns via `flow.llm_query` in `before_step`."""

    max_tokens: int | None = 80_000
    max_chars: int | None = None
    max_messages: int | None = None
    keep_head: int = 1
    keep_recent: int = 6
    model: str | None = None
    profiles: set[str] | None = None
    prompt: str = (
        "Summarize the agent's progress, key findings, files created/edited, and remaining work "
        "from these earlier turns concisely and accurately so the agent can continue seamlessly."
    )

    def _should_compact(self, agent: Agent, msgs: list[Message]) -> bool:
        if len(msgs) <= self.keep_head + self.keep_recent + 1:
            return False
        if self.max_messages is not None and len(msgs) > self.max_messages:
            return True
        total_chars = sum(len(m.text) + sum(len(str(tc)) for tc in m.all_tool_calls) for m in msgs)
        if self.max_chars is not None and total_chars > self.max_chars:
            return True
        if self.max_tokens is not None:
            last_in = 0
            for snap in reversed(agent.history):
                if snap.op == "step" and snap.usage.input_tokens:
                    last_in = snap.usage.input_tokens
                    break
            est_tokens = last_in if last_in else total_chars // 4
            if est_tokens > self.max_tokens:
                return True
        return False

    async def before_step(self, flow: Flow, agent: Agent) -> None:
        if self.profiles is not None and agent.profile not in self.profiles:
            return
        msgs = agent.messages()
        if not self._should_compact(agent, msgs):
            return
        tail_start = max(self.keep_head, len(msgs) - self.keep_recent)
        while tail_start > self.keep_head and msgs[tail_start].role == "tool":
            tail_start -= 1
        if tail_start <= self.keep_head:
            return
        middle = msgs[self.keep_head : tail_start]
        lines: list[str] = []
        for idx, m in enumerate(middle, start=self.keep_head):
            cmd_hint = ""
            if m.all_tool_calls:
                cmds = [str(tc.get("command", ""))[:200] for tc in m.all_tool_calls]
                cmd_hint = f" [bash: {'; '.join(cmds)}]"
            body = m.text[:2000]
            lines.append(f"[{idx}] {m.role}{cmd_hint}: {body}")
        transcript = "\n".join(lines)
        summary = await flow.llm_query(transcript, model=self.model, system=self.prompt)
        agent.compact(
            summary.strip() or "(empty summary)",
            keep_head=self.keep_head,
            keep_tail=self.keep_recent,
        )


__all__ = [
    "BUDGET_WARN_TEXT",
    "FINAL_TURN_AT",
    "AutoResume",
    "Budget",
    "CadenceWake",
    "Compact",
    "MaxAlive",
    "MaxChildren",
    "MaxDepth",
    "Stop",
    "WatchWake",
]
