"""Tau-style `Flow` facade: boots an embedded `Server` + local `Worker`s (all through one pathway)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path
from typing import Any, Literal

from .graph import Agent, Event, Graph, Message, NodeState
from .harness.base import Harness
from .harness.bash import BashRunner, LocalBashRunner
from .harness.bash_llm import BashHarness
from .harness.llm import LLMClient, build_client
from .hooks import Stop, WatchWake
from .server import Server
from .skills import discover_skills, format_skills_prompt
from .stream import Stream
from .worker import Worker

Until = Literal["done", "step", "idle"] | Callable[[Event], bool]

DEFAULT_PROMPT = """\
You are an autonomous coding agent with a single tool: `bash`.
Every turn MUST invoke `bash`. Keep calling `bash` across turns until your task is completely finished and verified.
ONLY run `spawnflow done` when your task is completely finished (terminal), OR `spawnflow idle` when pausing at 0 tokens to wait for messages/watches — NEVER append `spawnflow idle` or `spawnflow done` to an exploratory command.

Available `spawnflow` commands inside bash:
- `spawnflow done` — mark yourself DONE permanently when your task is completely finished
- `spawnflow idle` — pause in IDLE (0 tokens) while waiting for messages (`send`), watched KV writes (`watch`), or timers
- `spawnflow spawn [--fork] [--shared-workdir] [--key K] [--profile P] <task>` — spawn a child agent (idempotent on --key; add --fork to clone your current context zero-copy)
- `spawnflow status` — list all agents (id, name, profile, state, workdir)
- `spawnflow send <id|name> <msg>` — wake/message a specific agent
- `spawnflow put <key-or-prefix/> [--if-absent] <val>` — write to shared KV (trailing '/' appends; --if-absent for atomic claims)
- `spawnflow get <key>` / `spawnflow list [prefix]` — read shared KV
- `spawnflow watch <prefix> [--match STR]` / `spawnflow unwatch <prefix>` — opt-in wake when matching KV keys are written
- `spawnflow ctx` / `spawnflow drop <i>` / `spawnflow replace <i> <text>` — inspect or prune your own context window
- `spawnflow tools` / `spawnflow call <name> [json]` — invoke host tools (pass `-` to read JSON from stdin). Built-in: `llm_query` (`{"prompt": "..."}`) for fast one-shot sub-LLM calls.

Store code and artifacts in files in your workspace, and share findings/claims via `spawnflow put`.
For large semantic tasks (classifying or extracting across many lines/chunks), batch chunks into parallel `spawnflow call llm_query -` calls from Python/bash rather than writing brittle keyword heuristics.
"""


@dataclass(frozen=True)
class AgentProfile:
    """Blueprint / harness configuration for a class of agents."""

    model: str = ""
    system: str = DEFAULT_PROMPT
    reasoning_effort: str | None = None
    snapshot_workdir: bool = False
    require_bash: bool = True
    client: LLMClient | None = None
    harness: Harness | None = None
    skills: Sequence[str | Path] = ()

    def system_prompt(self) -> str:
        """System prompt with progressive-disclosure `<available_skills>` catalog appended if configured."""
        if not self.skills:
            return self.system
        discovered = discover_skills(self.skills)
        if not discovered:
            return self.system
        return f"{self.system.rstrip()}\n\n{format_skills_prompt(discovered)}"


def _boundary(until: Until) -> Callable[[Event], bool] | None:
    if until == "done":
        return None
    if until == "step":
        return lambda e: not e.ephemeral and e.kind == "step"
    if until == "idle":
        return lambda e: (
            not e.ephemeral and e.kind == "state" and e.data.get("state") == str(NodeState.IDLE)
        )
    if callable(until):
        return until
    raise ValueError(f"unsupported until boundary: {until!r}")


class Flow:
    """Live frontier executor: boots an embedded `Server` + local `Worker`s via one pathway."""

    def __init__(
        self,
        profiles: dict[str, AgentProfile],
        *,
        runner: BashRunner | None = None,
        llm: LLMClient | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        hooks: Iterable[Any] = (),
        concurrency: int = 8,
    ) -> None:
        if not profiles:
            raise ValueError("Flow requires at least one AgentProfile in `profiles`")
        self.profiles = dict(profiles)
        self.runner: BashRunner = runner or LocalBashRunner()
        self.llm = llm
        self.tools: dict[str, Callable[..., Any]] = {"llm_query": self.llm_query}
        if tools:
            self.tools.update(tools)
        self.hooks: list[Any] = list(hooks)
        self.concurrency = max(1, int(concurrency))

        self._streams: dict[str, Stream] = {}
        self._servers: dict[str, Server] = {}
        self._event_graphs: dict[int, Graph] = {}
        self._owned_clients: dict[tuple[str, str | None], LLMClient] = {}
        self._harnesses: dict[str, Harness] = self._build_harnesses()

    def _build_harnesses(self) -> dict[str, Harness]:
        out: dict[str, Harness] = {}
        for name, prof in self.profiles.items():
            if prof.harness is not None:
                out[name] = prof.harness
            else:
                out[name] = BashHarness(
                    model=prof.model,
                    reasoning_effort=prof.reasoning_effort,
                    require_bash=prof.require_bash,
                    client=prof.client or self.llm,
                    runner=self.runner,
                )
        return out

    # ---- client lifecycle ----

    async def llm_query(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str = "You are a concise, accurate assistant. Answer directly.",
    ) -> str:
        """One-shot sub-LLM call (no conversation history). Useful for parallel chunk classification/extraction."""
        default_prof = next(iter(self.profiles.values()))
        target_model = (
            model
            or default_prof.model
            or str(getattr(default_prof.harness, "model", "") or "")
            or os.environ.get("ANTHROPIC_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        )
        if not target_model and self.llm is None and default_prof.client is None:
            raise ValueError(
                "llm_query requires a model (set AgentProfile.model, harness.model, or pass model=...)"
            )
        prof = (
            default_prof if target_model == default_prof.model else AgentProfile(model=target_model)
        )
        client = self._client_for(prof)
        active_stream = next(iter(self._streams.values()), None)
        store = active_stream.g.store if active_stream is not None else None
        resp = await client.complete(
            target_model,
            system,
            [Message(sha="", role="user", text=prompt)],
            [],
            store=store,  # type: ignore[arg-type]
        )
        if active_stream is not None and not active_stream.g.store.readonly:
            active_stream.g.add_usage(resp.usage)
        return resp.text

    def _client_for(self, profile: AgentProfile) -> LLMClient:
        if profile.client is not None:
            return profile.client
        if self.llm is not None:
            return self.llm
        key = (profile.model, profile.reasoning_effort)
        client = self._owned_clients.get(key)
        if client is None:
            client = build_client(profile.model, reasoning_effort=profile.reasoning_effort)
            self._owned_clients[key] = client
        return client

    async def _close_clients(self) -> None:
        clients = list(self._owned_clients.values())
        self._owned_clients.clear()
        for c in clients:
            if (aclose := getattr(c, "aclose", None)) is not None:
                await aclose()
        for h in self._harnesses.values():
            if (aclose := getattr(h, "aclose", None)) is not None:
                await aclose()

    # ---- live control helpers ----

    def _stream(self, g: Graph, *, required: bool = False) -> Stream | None:
        s = self._streams.get(g.id)
        if s is None and required:
            raise RuntimeError(f"graph {g.dir} is not currently streaming on this Flow")
        return s

    def running(self, g: Graph) -> bool:
        return g.id in self._streams

    def elapsed(self, g: Graph) -> float:
        s = self._stream(g)
        return 0.0 if s is None else s.elapsed()

    def wake(self, g: Graph) -> None:
        s = self._stream(g)
        if s is not None:
            s.wake()

    def call_later(self, g: Graph, delay: float, fn: Callable[[], Any]) -> None:
        s = self._stream(g, required=True)
        assert s is not None
        s.call_later(delay, fn)

    async def wait_for(self, g: Graph, predicate: Callable[[], bool]) -> None:
        s = self._stream(g, required=True)
        assert s is not None
        await s.wait_for(predicate)

    def graph_for(self, event: Event) -> Graph | None:
        return self._event_graphs.get(id(event))

    def add_hook(self, g: Graph, hook: Any) -> None:
        s = self._stream(g, required=True)
        assert s is not None
        if hook not in s.hooks:
            s.hooks.append(hook)
            s.started_hooks.append(hook)
            if (start := getattr(hook, "start", None)) is not None:
                start(self, g)

    def remove_hook(self, g: Graph, hook: Any) -> None:
        s = self._stream(g)
        if s is None or hook not in s.hooks:
            return
        s.hooks.remove(hook)
        if hook in s.started_hooks:
            s.started_hooks.remove(hook)
            if (end := getattr(hook, "end", None)) is not None:
                end(self, g)

    def has_hook(self, g: Graph, hook: Any) -> bool:
        s = self._stream(g)
        return s is not None and hook in s.hooks

    async def stop(
        self,
        g: Graph,
        agent: Agent | str,
        *,
        reason: str = "stopped",
        subtree: bool = True,
    ) -> None:
        root = agent if isinstance(agent, Agent) else g.agent(agent)
        targets = root.subtree() if subtree else [root]
        s = self._stream(g)
        if s is not None:
            await s.cancel([a.id for a in targets])
        srv = self._servers.get(g.id)
        for a in targets:
            if srv is not None:
                srv.release_agent(a.id)
            if a.state != NodeState.IDLE:
                a.set_idle(reason=reason)

    def _before_launch(self, g: Graph, parent: Agent, task: str, profile: str) -> str | None:
        s = self._stream(g)
        if s is None:
            return None
        for hook in list(s.hooks):
            ask = getattr(hook, "before_launch", None)
            if ask is not None and (refused := ask(self, parent, task, profile)) is not None:
                return str(refused)
        return None

    # ---- core Tau driver loop (via Server + Worker) ----

    async def stream(
        self,
        g: Graph,
        *,
        until: Until = "done",
        hooks: Iterable[Any] = (),
        host: str | None = None,
    ) -> AsyncIterator[Event]:
        """Yield each `Event` as it lands until `until` matches or the `RUNNING` frontier is empty."""
        if g.id in self._streams:
            raise RuntimeError(f"graph {g.dir} is already streaming on this Flow")
        stop_at = _boundary(until)
        active_hooks = [*self.hooks, *hooks]
        if not any(isinstance(h, WatchWake) for h in active_hooks):
            active_hooks.append(WatchWake())
        stream = Stream(g, active_hooks)
        bind_host = host or getattr(self.runner, "bridge_host", "127.0.0.1")

        async with self._live(stream, host=bind_host) as worker:
            while True:
                stream.mark_seen()
                await self._run_due(stream)
                stream.reap()

                for ev in stream.drain():
                    self._event_graphs[id(ev)] = g
                    try:
                        await self._after_event(stream, ev)
                        yield ev
                        if stop_at is not None and stop_at(ev):
                            return
                    finally:
                        self._event_graphs.pop(id(ev), None)

                for agent in g.agents(state=NodeState.RUNNING):
                    if len(stream.tasks) >= self.concurrency:
                        break
                    if agent.id in stream.tasks:
                        continue
                    if not await self._before_step(stream, agent):
                        continue
                    task = asyncio.create_task(worker.run_one(agent_id=agent.id))
                    task.add_done_callback(lambda _t: stream.wake())
                    stream.tasks[agent.id] = task

                if stream.landed or stream.due:
                    continue
                if not stream.tasks and not g.agents(state=NodeState.RUNNING):
                    return
                await stream.wait_for_change()

    @asynccontextmanager
    async def _live(self, stream: Stream, *, host: str) -> AsyncIterator[Worker]:
        g = stream.g
        self._streams[g.id] = stream
        srv = Server(g, flow=self, loop=stream.loop, host=host, port=0)
        self._servers[g.id] = srv

        def _on_event(ev: Event) -> None:
            srv.broadcast_event(ev)
            stream.push(ev)

        g._event_listener = _on_event
        srv.start()
        worker = Worker(srv.url, self._harnesses, concurrency=self.concurrency)
        try:
            for hook in list(stream.hooks):
                if (start := getattr(hook, "start", None)) is not None:
                    res = start(self, g)
                    if isawaitable(res):
                        await res
                stream.started_hooks.append(hook)
            yield worker
        finally:
            stream.close_timers()
            await stream.cancel(list(stream.tasks))
            for hook in list(stream.started_hooks):
                if (end := getattr(hook, "end", None)) is not None:
                    res = end(self, g)
                    if isawaitable(res):
                        await res
            stream.started_hooks.clear()
            g._event_listener = None
            srv.close()
            self._servers.pop(g.id, None)
            self._streams.pop(g.id, None)
            if not self._streams:
                await self._close_clients()

    async def _run_due(self, stream: Stream) -> None:
        while stream.due:
            res = stream.due.popleft()()
            if isawaitable(res):
                await res

    async def _after_event(self, stream: Stream, event: Event) -> None:
        for hook in list(stream.hooks):
            after = getattr(hook, "after_event", None)
            if after is not None:
                res = after(self, event)
                if isawaitable(res):
                    await res

    async def _before_step(self, stream: Stream, agent: Agent) -> bool:
        for hook in list(stream.hooks):
            ask = getattr(hook, "before_step", None)
            if ask is None:
                continue
            verdict = ask(self, agent)
            if isawaitable(verdict):
                verdict = await verdict
            if isinstance(verdict, Stop):
                agent.set_idle(reason=verdict.reason)
                return False
            if isinstance(verdict, str) and verdict:
                agent.inject(verdict, reason="hook")
        return agent.state == NodeState.RUNNING

    async def arun(
        self,
        g: Graph,
        *,
        hooks: Iterable[Any] = (),
        consumers: Iterable[Any] = (),
    ) -> Graph:
        """Drive `g` until quiescence, fanning events out to read-only `consumers`."""
        cons = list(consumers)
        try:
            async for ev in self.stream(g, hooks=hooks):
                for c in cons:
                    c(ev, g)
        finally:
            for c in cons:
                if (close := getattr(c, "close", None)) is not None:
                    close()
        return g

    def run(
        self,
        g: Graph,
        *,
        hooks: Iterable[Any] = (),
        consumers: Iterable[Any] = (),
    ) -> Graph:
        """Synchronous convenience wrapper around `arun()`."""
        return asyncio.run(self.arun(g, hooks=hooks, consumers=consumers))
