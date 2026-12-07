"""Tau-style `Flow` driver, `AgentProfile`, and 2-state (`RUNNING <-> IDLE`) execution loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from inspect import isawaitable
from pathlib import Path
from typing import Any, Literal

from .bash import BASH_TOOL, BashRunner, LocalBashRunner, ensure_cli_shim
from .bridge import Bridge
from .graph import Agent, Event, Graph, Message, NodeState, _store_message
from .hooks import Stop, WatchWake
from .llm import BadRequestError, LLMClient, LLMResponse, build_client
from .stream import Stream

Until = Literal["done", "step", "idle"] | Callable[[Event], bool]

DEFAULT_PROMPT = """\
You are an autonomous coding agent with a single tool: `bash`.
Every turn MUST invoke `bash`. Keep calling `bash` across turns until your task is completely finished and verified.
ONLY run `spawnflow idle` when you have completely finished your task (e.g. written all required output files) OR after spawning child agents to wait for them — NEVER append `spawnflow idle` to an exploratory command.

Available `spawnflow` commands inside bash:
- `spawnflow idle` — transition to IDLE (0 tokens) ONLY when finished or waiting on spawned children/peers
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

NO_BASH_NUDGE = "[error: no bash tool call — run `bash` to keep working, or run `spawnflow idle` when finished/waiting]"
MAX_NO_BASH_STREAK = 3


@dataclass(frozen=True)
class AgentProfile:
    """Blueprint / driver configuration for a class of agents."""

    model: str
    system: str = DEFAULT_PROMPT
    reasoning_effort: str | None = None
    snapshot_workdir: bool = False
    require_bash: bool = True
    client: LLMClient | None = None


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
    """Live frontier executor: `stream(g)` is the core loop; `arun`/`run` drain it."""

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
        self._event_graphs: dict[int, Graph] = {}
        self._owned_clients: dict[tuple[str, str | None], LLMClient] = {}
        self._idle_requested: set[str] = set()
        self._no_bash_streak: dict[str, int] = {}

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
        target_model = model or default_prof.model
        prof = (
            default_prof if target_model == default_prof.model else AgentProfile(model=target_model)
        )
        client = self._client_for(prof)
        # Use any active graph's store (only needed if store is touched; messages have no blobs)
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
            aclose = getattr(c, "aclose", None)
            if aclose is not None:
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
        for a in targets:
            if a.state != NodeState.IDLE:
                a.set_idle(reason=reason)

    def _request_idle(self, agent_id: str) -> None:
        self._idle_requested.add(agent_id)

    def _before_launch(self, g: Graph, parent: Agent, task: str, profile: str) -> str | None:
        s = self._stream(g)
        if s is None:
            return None
        for hook in list(s.hooks):
            ask = getattr(hook, "before_launch", None)
            if ask is not None and (refused := ask(self, parent, task, profile)) is not None:
                return str(refused)
        return None

    # ---- core Tau driver loop ----

    def _check_can_stream(self, g: Graph) -> None:
        if g.id in self._streams:
            raise RuntimeError(f"graph {g.dir} is already streaming on this Flow")

    async def stream(
        self,
        g: Graph,
        *,
        until: Until = "done",
        hooks: Iterable[Any] = (),
    ) -> AsyncIterator[Event]:
        self._check_can_stream(g)
        stop_at = _boundary(until)
        all_hooks = [*self.hooks, *hooks]
        if not any(isinstance(h, WatchWake) for h in all_hooks):
            all_hooks.append(WatchWake())

        stream = self._streams[g.id] = Stream(g, all_hooks)
        bin_dir = ensure_cli_shim(g.dir / ".spawnflow" / "bin")
        bridge_host = getattr(self.runner, "bridge_host", "127.0.0.1")
        try:
            async with self._live(stream, bridge_host=bridge_host) as bridge:
                while True:
                    stream.mark_seen()
                    await self._run_due(stream)
                    stream.reap()

                    if stream.landed:
                        stop = False
                        for event in stream.drain():
                            self._event_graphs[id(event)] = g
                            try:
                                if not event.ephemeral:
                                    await self._after_event(stream, event)
                                yield event
                                stop = stop or (stop_at is not None and stop_at(event))
                            finally:
                                self._event_graphs.pop(id(event), None)
                        if stop:
                            return
                        continue

                    for agent in g.agents(state=NodeState.RUNNING):
                        if agent.id in stream.tasks or len(stream.tasks) >= self.concurrency:
                            continue
                        if await self._before_step(stream, agent):
                            self._start_step(stream, agent, bridge.url, bin_dir)

                    if stream.landed:
                        continue
                    if not stream.tasks:
                        return
                    await stream.wait_for_change()
        finally:
            del self._streams[g.id]

    @asynccontextmanager
    async def _live(self, stream: Stream, *, bridge_host: str) -> AsyncIterator[Bridge]:
        g = stream.g
        errors: list[BaseException] = []
        failing = True
        g._event_listener = stream.push
        try:
            async with Bridge(g, self, host=bridge_host) as bridge:
                for hook in list(stream.hooks):
                    stream.started_hooks.append(hook)
                    if (start := getattr(hook, "start", None)) is not None:
                        start(self, g)
                yield bridge
                failing = False
        finally:
            try:
                stream.close_timers()
                await stream.cancel(list(stream.tasks))
                for event in stream.drain():
                    if not event.ephemeral:
                        self._event_graphs[id(event)] = g
                        try:
                            await self._after_event(stream, event)
                        except Exception as err:  # noqa: BLE001
                            errors.append(err)
                            break
                        finally:
                            self._event_graphs.pop(id(event), None)
            finally:
                for hook in reversed(list(stream.started_hooks)):
                    if (end := getattr(hook, "end", None)) is not None:
                        try:
                            end(self, g)
                        except Exception as err:  # noqa: BLE001
                            errors.append(err)
                g._event_listener = None
                await self._close_clients()
        if errors and not failing:
            raise errors[0]

    async def _run_due(self, stream: Stream) -> None:
        while stream.due:
            fn = stream.due.popleft()
            res = fn()
            if isawaitable(res):
                await res

    async def _after_event(self, stream: Stream, event: Event) -> None:
        # Built-in parent wake when a child enters IDLE
        if (
            event.kind == "state"
            and event.agent_id is not None
            and event.data.get("state") == str(NodeState.IDLE)
        ):
            child = stream.g.agent(event.agent_id)
            if child.parent_id is not None:
                parent = stream.g.agent(child.parent_id)
                if parent.state == NodeState.IDLE:
                    parent.inject(
                        f"[idle: child {child.name} ({child.id}) finished — check workspace or `spawnflow list`]",
                        from_agent_id=child.id,
                        reason="child_idle",
                    )

        for hook in list(stream.hooks):
            fn = getattr(hook, "after_event", None)
            if fn is not None:
                res = fn(self, event)
                if isawaitable(res):
                    await res

    async def _before_step(self, stream: Stream, agent: Agent) -> bool:
        notes: list[str] = []
        for hook in list(stream.hooks):
            ask = getattr(hook, "before_step", None)
            decision = ask(self, agent) if ask is not None else None
            if isawaitable(decision):
                decision = await decision
            if isinstance(decision, Stop):
                agent.set_idle(reason=decision.reason)
                return False
            if isinstance(decision, str) and decision:
                notes.append(decision)
        for note in notes:
            agent.inject(note, reason="hook")
        return True

    def _start_step(self, stream: Stream, agent: Agent, bridge_url: str, bin_dir: Path) -> None:
        task = asyncio.create_task(self._step(stream.g, agent, bridge_url, bin_dir))
        task.add_done_callback(lambda _t: stream.wake())
        stream.tasks[agent.id] = task

    # ---- convenience runners ----

    async def arun(
        self,
        g: Graph,
        *,
        hooks: Iterable[Any] = (),
        consumers: Iterable[Any] = (),
    ) -> Graph:
        consumer_list = list(consumers)
        try:
            async for event in self.stream(g, hooks=hooks):
                for c in consumer_list:
                    res = c(event, g)
                    if isawaitable(res):
                        await res
        finally:
            for c in consumer_list:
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
        return asyncio.run(self.arun(g, hooks=hooks, consumers=consumers))

    # ---- single agent step (atomic commit boundary) ----

    def _meter_line(self, g: Graph, agent: Agent) -> str:
        steps = sum(1 for s in agent.history if s.op == "step") + 1
        u = agent.usage
        parts = [f"turn {steps}", f"{u.total_tokens:,} tok"]
        for w in agent.watches:
            unread = g.unread_count(agent.id, w.prefix)
            if unread:
                parts.append(f"{w.prefix or 'kv'}: {unread} new")
        kids = agent.children()
        if kids:
            running_k = sum(1 for c in kids if c.state == NodeState.RUNNING)
            idle_k = len(kids) - running_k
            parts.append(f"children: {running_k} running, {idle_k} idle")
        return f"[{' | '.join(parts)}]"

    async def _complete_with_recovery(
        self,
        client: LLMClient,
        profile: AgentProfile,
        g: Graph,
        agent: Agent,
        msgs: list[Message],
    ) -> LLMResponse:
        for attempt in range(3):
            try:
                resp = await client.complete(
                    profile.model,
                    profile.system,
                    msgs,
                    [BASH_TOOL],
                    store=g.store,
                )
            except BadRequestError:
                agent.strip_reasoning()
                msgs = agent.messages()
                resp = await client.complete(
                    profile.model,
                    profile.system,
                    msgs,
                    [BASH_TOOL],
                    store=g.store,
                )
            if resp.text.strip() or resp.calls or resp.incomplete or attempt == 2:
                return resp
        return resp

    async def _step(self, g: Graph, agent: Agent, bridge_url: str, bin_dir: Path) -> None:
        profile = self.profiles[agent.profile]
        client = self._client_for(profile)

        g._emit("step_start", agent_id=agent.id, ephemeral=True)

        step_start_ts = time.time()
        base_head_sha = agent.head.sha
        msgs = agent.messages()
        meter = self._meter_line(g, agent)
        msgs_with_meter = [
            *msgs,
            Message(sha="", role="user", text=meter),
        ]

        resp = await self._complete_with_recovery(client, profile, g, agent, msgs_with_meter)
        calls = resp.calls

        # Truncated response with no tool call -> inject continuation note
        if resp.incomplete and not calls:
            a_sha = _store_message(
                g.store,
                "assistant",
                resp.text,
                reasoning_items=resp.reasoning_items,
                usage=resp.usage,
            )
            u_sha = _store_message(
                g.store,
                "user",
                "[response truncated — continue with a bash tool call]",
            )
            head = agent.head
            agent._commit(
                op="step",
                state=NodeState.RUNNING,
                message_shas=[*head.message_shas, a_sha, u_sha],
                usage=resp.usage,
                tree_sha=head.tree_sha,
                event_kind="step",
                event_data={"incomplete": True, "usage": resp.usage.as_dict()},
            )
            return

        # Plain text reply with NO bash call
        if not calls:
            a_sha = _store_message(
                g.store,
                "assistant",
                resp.text,
                reasoning_items=resp.reasoning_items,
                usage=resp.usage,
            )
            if not profile.require_bash:
                head = agent.head
                agent._commit(
                    op="step",
                    state=NodeState.IDLE,
                    message_shas=[*head.message_shas, a_sha],
                    usage=resp.usage,
                    tree_sha=head.tree_sha,
                    event_kind="step",
                    event_data={"text": resp.text[:200], "usage": resp.usage.as_dict()},
                )
                g._emit(
                    "state",
                    agent_id=agent.id,
                    sha=agent.head.sha,
                    data={"state": str(NodeState.IDLE), "reason": "idle"},
                )
                return

            streak = self._no_bash_streak.get(agent.id, 0) + 1
            self._no_bash_streak[agent.id] = streak
            head = agent.head
            if streak >= MAX_NO_BASH_STREAK:
                self._no_bash_streak[agent.id] = 0
                agent._commit(
                    op="step",
                    state=NodeState.IDLE,
                    message_shas=[*head.message_shas, a_sha],
                    usage=resp.usage,
                    tree_sha=head.tree_sha,
                    event_kind="step",
                    event_data={"text": resp.text[:200], "usage": resp.usage.as_dict()},
                )
                g._emit(
                    "state",
                    agent_id=agent.id,
                    sha=agent.head.sha,
                    data={"state": str(NodeState.IDLE), "reason": "no_bash_limit"},
                )
                return

            nudge_sha = _store_message(g.store, "user", NO_BASH_NUDGE)
            agent._commit(
                op="step",
                state=NodeState.RUNNING,
                message_shas=[*head.message_shas, a_sha, nudge_sha],
                usage=resp.usage,
                tree_sha=head.tree_sha,
                event_kind="step",
                event_data={"no_bash": True, "usage": resp.usage.as_dict()},
            )
            return

        # Normal bash tool call(s)
        self._no_bash_streak[agent.id] = 0
        self._idle_requested.discard(agent.id)

        tool_outputs: list[tuple[str, str]] = []
        env = {
            "SPAWNFLOW_URL": bridge_url,
            "SPAWNFLOW_AGENT_ID": agent.id,
            "SPAWNFLOW_GRAPH_DIR": str(g.dir),
        }

        for tc in calls:
            tc_id = str(tc.get("id", "call_0"))
            if tc.get("invalid"):
                tool_outputs.append((tc_id, f"[invalid bash tool call: {tc['invalid']}]"))
                continue
            cmd = str(tc.get("command", ""))
            timeout = float(tc["timeout"]) if tc.get("timeout") is not None else 120.0
            g._emit(
                "tool_start",
                agent_id=agent.id,
                data={"command": cmd},
                ephemeral=True,
            )
            res = await self.runner.run(
                agent.workdir,
                cmd,
                timeout=timeout,
                env=env,
                bin_dir=bin_dir,
            )
            out_text = res.output
            if res.exit_code != 0:
                out_text = f"{out_text}\n[exit code: {res.exit_code}]".lstrip()
            tool_outputs.append((tc_id, out_text))

        # Atomic commit: (assistant_msg, all tool_outputs) land together
        a_sha = _store_message(
            g.store,
            "assistant",
            resp.text,
            tool_calls=calls,
            reasoning_items=resp.reasoning_items,
            usage=resp.usage,
        )
        t_shas = [
            _store_message(g.store, "tool", out_text, call_id=tc_id)
            for tc_id, out_text in tool_outputs
        ]

        # Re-read latest head (preserving any rlm drop/replace or incoming messages during bash)
        latest_head = agent.head
        tree_sha = (
            g.store.snapshot_dir(agent.workdir)
            if profile.snapshot_workdir
            else latest_head.tree_sha
        )

        # Check if agent called `rlm idle` during bash (and no new message/watched update arrived)
        wants_idle = agent.id in self._idle_requested
        self._idle_requested.discard(agent.id)
        had_incoming_msg = latest_head.sha != base_head_sha and latest_head.op in (
            "send",
            "inject",
            "watch_wake",
        )
        had_watched_update = False
        if wants_idle and not had_incoming_msg and agent.watches:
            for w in agent.watches:
                for entry in g.store.list_kv(w.prefix, after_ts=step_start_ts):
                    if entry.get("author") != agent.id and w.matches(
                        str(entry.get("key", "")), str(entry.get("value", ""))
                    ):
                        had_watched_update = True
                        break
                if had_watched_update:
                    break
        had_child_idle = (
            wants_idle
            and not had_incoming_msg
            and any(
                c.state == NodeState.IDLE and c.head.ts >= step_start_ts for c in agent.children()
            )
        )
        next_state = (
            NodeState.IDLE
            if (
                wants_idle
                and not had_incoming_msg
                and not had_watched_update
                and not had_child_idle
            )
            else NodeState.RUNNING
        )

        snap = agent._commit(
            op="step",
            state=next_state,
            message_shas=[*latest_head.message_shas, a_sha, *t_shas],
            usage=resp.usage,
            tree_sha=tree_sha,
            event_kind="step",
            event_data={
                "tool_calls": [str(tc.get("command", ""))[:120] for tc in calls],
                "usage": resp.usage.as_dict(),
            },
        )

        if next_state == NodeState.IDLE:
            g._emit(
                "state",
                agent_id=agent.id,
                sha=snap.sha,
                data={"state": str(NodeState.IDLE), "reason": "idle"},
            )
