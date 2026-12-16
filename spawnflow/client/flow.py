from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from ..api.protocol import describe_harness, describe_hook
from ..graph import Agent, Event, Graph, Message, NodeState
from ..guidance import Guidance, PromptPreview, render_prompt, resolve_guidance
from ..harness import ACPHarness, BashHarness, ClaudeCodeHarness, CodexHarness, ShellHarness
from ..harness.base import Harness
from ..harness.bash import BashRunner, LocalBashRunner, bash_contract
from ..harness.llm import LLMClient, build_client
from ..hooks import WatchWake
from ..skills import discover_skills
from .client import Stream, current_graph
from .daemon import disclose_snapshot

Until = Literal["done", "step", "idle"] | Callable[[Event], bool]

# Deprecated: the default caller instruction is empty. Legacy DEFAULT_PROMPT + extra
# now supplies just the caller's text; guidance and the tool contract are separate.
DEFAULT_PROMPT = ""


@dataclass(frozen=True)
class AgentProfile:
    """Blueprint / harness configuration for a class of agents."""

    model: str = ""
    system: str = DEFAULT_PROMPT
    reasoning_effort: str | None = None
    snapshot_workdir: bool | None = None
    require_bash: bool = True
    client: LLMClient | None = None
    harness: Harness | None = None
    skills: Sequence[str | Path] = ()
    concurrency: int | None = None
    guidance: Guidance = "minimal"
    _sections: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.concurrency is not None and self.concurrency < 1:
            raise ValueError("profile concurrency must be positive")
        sections = resolve_guidance(self.guidance)
        object.__setattr__(self, "_sections", sections)
        if not isinstance(self.guidance, str):
            object.__setattr__(self, "guidance", tuple(sections))

    def preview_prompt(self, task: str, *, workdir: str | Path = ".") -> PromptPreview:
        """Inspect spawnflow's inputs to a fresh session without running a model."""
        harness = self.harness
        contract = ""
        if harness is None or isinstance(harness, BashHarness):
            kind = "bash"
            contract = bash_contract(self.require_bash if harness is None else harness.require_bash)
        elif isinstance(harness, ShellHarness):
            kind = harness._label
        elif isinstance(harness, ClaudeCodeHarness):
            kind = "claude"
        elif isinstance(harness, CodexHarness):
            kind = "codex"
        elif isinstance(harness, ACPHarness):
            kind = "acp"
        else:
            kind = "custom"
        return render_prompt(
            task,
            self.system,
            self._sections,
            discover_skills(self.skills),
            kind=kind,
            workdir=Path(workdir),
            contract=contract,
        )

    def system_prompt(self) -> str:
        """Instructions without the task. Use preview_prompt to inspect delivery."""
        return self.preview_prompt("").instructions


class Flow:
    """SDK for submitting and observing runs on the shared Engine."""

    def __init__(
        self,
        profiles: dict[str, AgentProfile],
        *,
        runner: BashRunner | None = None,
        llm: LLMClient | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        hooks: Iterable[Any] = (),
        concurrency: int = 8,
        snapshot_workdir: bool = True,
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
        self.snapshot_workdir = snapshot_workdir
        self._disclosed: set[tuple[Path, Path]] = set()

        self._streams: dict[str, Stream] = {}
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
        agent: Agent | str | None = None,
        _caller: str | None = None,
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
        graph = current_graph.get()
        store = graph.store if graph is not None else None
        resp = await client.complete(
            target_model,
            system,
            [Message(sha="", role="user", text=prompt)],
            [],
            store=store,  # type: ignore[arg-type]
        )
        if graph is not None and not graph.store.readonly:
            if isinstance(agent, Agent):
                agent_id = agent.id
            elif agent:
                agent_id = str(agent)
            else:
                agent_id = _caller
            graph.add_usage(resp.usage, agent_id)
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
        return self._event_graphs.get(id(event), current_graph.get())

    def add_hooks(self, *hooks: Any, prepend: bool = False) -> Self:
        """Configure hooks for future runs, preserving order and leaving live streams alone."""
        if prepend:
            self.hooks[:0] = hooks
        else:
            self.hooks.extend(hooks)
        return self

    def has_hook(self, g: Graph, hook: Any) -> bool:
        s = self._stream(g)
        return s is not None and hook in s.hooks

    def add_hook(self, g: Graph, hook: Any) -> None:
        stream = self._stream(g, required=True)
        if hook not in stream.hooks:
            index = len(stream.hooks)
            stream.hooks.append(hook)
            stream.update_hook(index, describe_hook(hook, index))

    def remove_hook(self, g: Graph, hook: Any) -> None:
        stream = self._stream(g)
        if stream and hook in stream.hooks:
            index = stream.hooks.index(hook)
            stream.update_hook(index, None)
            stream.hooks[index] = None
            if hook in stream.started_hooks:
                stream.started_hooks.remove(hook)
                if end := getattr(hook, "end", None):
                    end(self, g)

    async def stop(self, g: Graph, agent: Agent | str, *, reason="stopped", subtree=True):
        root = agent if isinstance(agent, Agent) else g.agent(agent)
        if stream := self._stream(g):
            await stream.ready
            stream.stop(agent=root.id, reason=reason, subtree=subtree)
        else:
            for a in root.subtree() if subtree else [root]:
                if a.state == NodeState.RUNNING:
                    a.set_idle(reason=reason)

    def _snapshot_enabled(self, profile: str) -> bool:
        spec = self.profiles.get(profile)
        return self.snapshot_workdir and (spec is None or spec.snapshot_workdir is not False)

    def _disclose_snapshot(self, g: Graph, profile: str, workdir: Path) -> None:
        if not self._snapshot_enabled(profile):
            return
        key = (g.dir, workdir.resolve())
        if key not in self._disclosed:
            disclose_snapshot(workdir, g.dir)
            self._disclosed.add(key)

    def _config(self, stream):
        profiles = {}
        for name, prof in self.profiles.items():
            harness = self._harnesses[name]
            spec = describe_harness(harness)
            profiles[name] = dict(
                system=prof.system,
                guidance=prof._sections,
                skills=[
                    dict(name=s.name, description=s.description, path=str(s.path))
                    for s in discover_skills(prof.skills)
                ],
                model=prof.model or getattr(harness, "model", ""),
                snapshot=self._snapshot_enabled(name),
                external=not isinstance(harness, BashHarness),
                harness=spec,
                client=spec is None,
                concurrency=prof.concurrency,
            )
        return dict(
            profiles=profiles,
            snapshot_workdir=self.snapshot_workdir,
            concurrency=self.concurrency,
            slots=self.concurrency if any(p["client"] for p in profiles.values()) else 0,
            hooks=[describe_hook(h, i) for i, h in enumerate(stream.hooks)],
            until="predicate" if callable(stream.until) else stream.until,
        )

    async def stream(
        self,
        g: Graph,
        *,
        until: Until = "done",
        hooks: Iterable[Any] = (),
        host: str | None = None,
    ) -> AsyncIterator[Event]:
        """Submit one finite run. Only the Engine decides which turn executes next."""
        if g.id in self._streams:
            raise RuntimeError(f"graph {g.dir} is already streaming on this Flow")
        if not callable(until) and until not in ("done", "idle", "step"):
            raise ValueError(f"unsupported until boundary: {until!r}")
        for agent in g.agents():
            if agent.state != NodeState.DONE and not agent.meta.get("host_owned"):
                self._disclose_snapshot(g, agent.profile, agent.workdir)
        active = [*self.hooks, *hooks]
        if not any(isinstance(h, WatchWake) for h in active):
            active.append(WatchWake())
        stream = Stream(g, active, flow=self, until=until)
        config = self._config(stream)
        self._streams[g.id] = stream
        try:
            address = host or getattr(self.runner, "bridge_host", "127.0.0.1")
            async with stream.connected(address, config, self._harnesses):
                while (event := await stream.events.get()) is not None:
                    self._event_graphs[id(event)] = g
                    try:
                        yield event
                    finally:
                        self._event_graphs.pop(id(event), None)
        finally:
            self._streams.pop(g.id, None)
            if not self._streams:
                await self._close_clients()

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
            async with aclosing(self.stream(g, hooks=hooks)) as events:
                async for ev in events:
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
