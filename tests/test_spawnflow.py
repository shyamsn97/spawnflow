"""Comprehensive offline tests for the spawnflow v2 Graph State Machine, Stream, Hooks, KV & Bridge."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from spawnflow import (
    AgentProfile,
    AutoResume,
    Budget,
    CadenceWake,
    Compact,
    DockerBashRunner,
    Event,
    Flow,
    Graph,
    LiveTree,
    LLMResponse,
    MaxAlive,
    MaxChildren,
    MaxDepth,
    Message,
    NodeState,
    ObjectStore,
    TraceLogger,
    Usage,
    WatchWake,
)


class ScriptedLLM:
    """Deterministic fake LLM for offline tests."""

    def __init__(self, handler: Callable[[list[Message], int], LLMResponse]) -> None:
        self.handler = handler
        self.calls: int = 0
        self.seen_messages: list[list[Message]] = []

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore,
    ) -> LLMResponse:
        self.calls += 1
        self.seen_messages.append(messages)
        return self.handler(messages, self.calls)


def _bash(cmd: str, cid: str = "c1", text: str = "", usage: Usage | None = None) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=({"id": cid, "command": cmd},),
        usage=usage or Usage(input_tokens=10, output_tokens=5, cost_usd=0.01),
    )


def test_mandatory_bash_nudge_and_explicit_idle(tmp_path: Path) -> None:
    """Plain text without bash triggers a nudge; explicit `spawnflow idle` transitions RUNNING -> IDLE."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", task="Do work", workdir=tmp_path / "work")

    def handler(msgs: list[Message], n: int) -> LLMResponse:
        if n == 1:
            return LLMResponse(text="Let me think out loud without calling bash.")
        if n == 2:
            assert any("no bash tool call" in m.text for m in msgs)
            return _bash("echo hello > out.txt && spawnflow idle", text="Done!")
        return _bash("spawnflow idle")

    llm = ScriptedLLM(handler)
    flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=llm)
    flow.run(g)

    assert llm.calls == 2
    assert root.state == NodeState.IDLE
    assert (tmp_path / "work" / "out.txt").read_text().strip() == "hello"
    assert root.last_message == "Done!"


def test_no_bash_safety_valve_after_three_turns(tmp_path: Path) -> None:
    """3 consecutive plain-text turns without bash transition to IDLE via safety valve."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", task="Stubborn model")
    llm = ScriptedLLM(lambda _m, n: LLMResponse(text=f"plain {n}"))
    flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=llm)
    flow.run(g)

    assert llm.calls == 3
    assert root.state == NodeState.IDLE
    events = g.events()
    assert any(e.kind == "state" and e.data.get("reason") == "no_bash_limit" for e in events)


def test_stream_until_pause_inject_and_resume(tmp_path: Path) -> None:
    """Tau-style flow.stream(g, until=...) pauses cleanly, lets caller inject, and resumes."""

    async def _run() -> None:
        g = Graph.open(tmp_path / "run")
        root = g.spawn("worker", task="Count steps")

        def handler(msgs: list[Message], n: int) -> LLMResponse:
            if any("STOP NOW" in m.text for m in msgs):
                return _bash("spawnflow put result/final stopped && spawnflow idle")
            return _bash(f"echo step_{n}")

        llm = ScriptedLLM(handler)
        flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=llm)

        # Pause after 2 steps
        steps = 0

        def two_steps(e: Event) -> bool:
            nonlocal steps
            if not e.ephemeral and e.kind == "step":
                steps += 1
            return steps >= 2

        seen: list[Event] = []
        async for ev in flow.stream(g, until=two_steps):
            seen.append(ev)

        assert steps == 2
        assert root.state == NodeState.RUNNING
        assert not flow.running(g)

        # Inject steering message and resume to completion
        root.inject("STOP NOW")
        await flow.arun(g)

        assert root.state == NodeState.IDLE
        assert g.get("result/final") == "stopped"

        # Replay from events.jsonl matches durable events
        replayed = g.events()
        assert len(replayed) >= 4
        assert [e.seq for e in replayed] == list(range(1, len(replayed) + 1))

    asyncio.run(_run())


def test_kv_atomic_if_absent_append_and_watch_wake(tmp_path: Path) -> None:
    """KV supports atomic --if-absent claims, trailing '/' append, and WatchWake (with author exclusion)."""
    g = Graph.open(tmp_path / "run")

    # Atomic claim
    k1, ok1 = g.put("tasks/t1", "alice", if_absent=True)
    k2, ok2 = g.put("tasks/t1", "bob", if_absent=True)
    assert (k1, ok1) == ("tasks/t1", True)
    assert (k2, ok2) == ("tasks/t1", False)
    assert g.get("tasks/t1") == "alice"

    # Append-only trailing '/'
    fk1, _ = g.put("forum/", "first")
    fk2, _ = g.put("forum/", "second")
    assert fk1.startswith("forum/") and fk2.startswith("forum/") and fk1 != fk2
    assert len(g.list("forum/")) == 2

    # Peer watch-wake: alice watches tasks/ and goes IDLE; bob writes tasks/t2 -> wakes alice!
    alice = g.spawn("peer", name="alice", task="Watch tasks")
    bob = g.spawn("peer", name="bob", task="Post task")
    alice.watch("tasks/")

    counts = {"alice": 0, "bob": 0}

    def handler(msgs: list[Message], _n: int) -> LLMResponse:
        is_alice = "Watch tasks" in msgs[0].text
        who = "alice" if is_alice else "bob"
        counts[who] += 1
        if is_alice:
            if counts["alice"] == 1:
                # Alice posts her own key (must NOT self-wake) and goes IDLE
                return _bash("spawnflow put tasks/self_note hi && spawnflow idle")
            # Woken by bob's post!
            return _bash(
                "spawnflow get tasks/t2 > /dev/null && spawnflow put done/alice ok && spawnflow idle"
            )
        else:
            if counts["bob"] == 1:
                return _bash("sleep 0.05 && spawnflow put tasks/t2 'for alice' && spawnflow idle")
            return _bash("spawnflow idle")

    flow = Flow(
        profiles={"peer": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        hooks=[WatchWake(min_gap=0.0)],
    )
    flow.run(g)

    assert counts["alice"] == 2
    assert g.get("done/alice") == "ok"
    assert alice.state == NodeState.IDLE and bob.state == NodeState.IDLE


def test_self_replication_idempotent_key_and_parent_wake(tmp_path: Path) -> None:
    """Parent spawns child with --key (idempotent), sleeps IDLE, and auto-wakes when child goes IDLE."""
    g = Graph.open(tmp_path / "run")
    lead = g.spawn("worker", name="lead", task="Lead task")

    lead_turns = 0
    child_turns = 0

    def handler(msgs: list[Message], _n: int) -> LLMResponse:
        nonlocal lead_turns, child_turns
        if "Lead task" in msgs[0].text:
            lead_turns += 1
            if lead_turns == 1:
                # Spawn twice with same --key -> must create only ONE child
                return _bash(
                    "spawnflow spawn --key k1 'Child task' && spawnflow spawn --key k1 'Child task' && spawnflow idle"
                )
            return _bash(
                "spawnflow get child/out > /dev/null && spawnflow put lead/done yes && spawnflow idle"
            )
        child_turns += 1
        return _bash("spawnflow put child/out 42 && spawnflow idle")

    flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=ScriptedLLM(handler))
    flow.run(g)

    assert len(lead.children()) == 1
    assert lead_turns == 2
    assert child_turns == 1
    assert g.get("lead/done") == "yes"


def test_hooks_max_depth_children_alive_budget_and_auto_resume(tmp_path: Path) -> None:
    """MaxDepth/MaxChildren/MaxAlive gate spawns; AutoResume continues until Budget stops."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", name="root", task="Try spawning and iterating")

    turns = 0

    def handler(_msgs: list[Message], _n: int) -> LLMResponse:
        nonlocal turns
        turns += 1
        if turns == 1:
            return _bash(
                "spawnflow spawn 'c1' && spawnflow spawn 'c2' || true; spawnflow idle",
                usage=Usage(input_tokens=100, output_tokens=50, cost_usd=0.6),
            )
        return _bash(
            "spawnflow idle",
            usage=Usage(input_tokens=100, output_tokens=50, cost_usd=0.6),
        )

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        hooks=[
            MaxChildren(1),
            MaxDepth(1),
            MaxAlive(5),
            AutoResume(),
            Budget(usd=1.0),
        ],
    )
    buf = io.StringIO()
    flow.run(g, consumers=[TraceLogger(stream=buf), LiveTree(rich=False)])

    # MaxChildren(1) allowed c1, refused c2
    assert len(root.children()) == 1
    # Budget stopped the AutoResume loop cleanly (never infinite; root + child get 1 wrap-up turn)
    assert root.state == NodeState.IDLE
    assert turns <= 6
    assert "spawn" in buf.getvalue()


def test_fork_restores_workspace_and_isolates_watches(tmp_path: Path) -> None:
    """Forking at an earlier snapshot restores workspace files, shares transcript, and clears watches."""
    g = Graph.open(tmp_path / "run")
    wd = tmp_path / "orig"
    wd.mkdir()
    (wd / "state.txt").write_text("v1")

    worker = g.spawn("worker", name="w", task="Edit state", workdir=wd, snapshot_workdir=True)
    worker.watch("tasks/")
    snap1 = worker.head.sha

    llm = ScriptedLLM(lambda _m, _n: _bash("echo v2 > state.txt && spawnflow idle"))
    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted", snapshot_workdir=True)},
        llm=llm,
    )
    flow.run(g)
    assert (wd / "state.txt").read_text().strip() == "v2"

    # Fork back to snap1 into a fresh workdir
    branch_dir = tmp_path / "branch1"
    branch = worker.fork(at=snap1, name="branch1", workdir=branch_dir)
    assert (branch_dir / "state.txt").read_text().strip() == "v1"
    assert (wd / "state.txt").read_text().strip() == "v2"  # original untouched
    assert branch.watches == ()  # clean fork isolation


def test_context_editing_and_host_tools_via_bridge(tmp_path: Path) -> None:
    """Agents can edit context (`spawnflow ctx/drop/replace`) and invoke host Python tools (`spawnflow call`)."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", task="Use host tool and edit context")

    def add(a: int, b: int) -> int:
        """Add two integers on the host."""
        return a + b

    async def async_mul(x: int, y: int) -> int:
        await asyncio.sleep(0.01)
        return x * y

    def handler(_msgs: list[Message], n: int) -> LLMResponse:
        if n == 1:
            return _bash(
                'spawnflow tools && spawnflow call add \'{"a": 3, "b": 4}\' > sum.txt '
                '&& spawnflow call mul \'{"x": 6, "y": 7}\' > prod.txt '
                "&& spawnflow ctx && spawnflow replace 0 'compacted task' && spawnflow idle"
            )
        return _bash("spawnflow idle")

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        tools={"add": add, "mul": async_mul},
    )
    flow.run(g)

    assert (root.workdir / "sum.txt").read_text().strip() == "7"
    assert (root.workdir / "prod.txt").read_text().strip() == "42"
    assert root.messages()[0].text == "compacted task"


def test_cadence_wake_and_readonly_store_and_docker_cmd(tmp_path: Path) -> None:
    """CadenceWake wakes IDLE stewards; readonly store blocks writes; DockerBashRunner builds valid cmd."""
    g = Graph.open(tmp_path / "run")
    g.spawn("steward", name="s1", task="Audit")

    calls = 0

    def handler(_msgs: list[Message], _n: int) -> LLMResponse:
        nonlocal calls
        calls += 1
        return _bash("spawnflow idle")

    # Budget stops after 0.12s while CadenceWake ticks every 0.04s
    flow = Flow(
        profiles={"steward": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        hooks=[CadenceWake(profiles={"steward": 0.04}), Budget(seconds=0.12)],
    )
    flow.run(g)
    assert calls >= 1

    # Readonly store rejects mutations
    ro = Graph.open(tmp_path / "run", readonly=True)
    assert len(ro.agents()) == 1
    with pytest.raises(PermissionError):
        ro.put("x", "y")

    # DockerBashRunner command builder
    runner = DockerBashRunner("python:3.12-slim")
    cmd = runner.build_cmd(
        tmp_path,
        "echo hi",
        env={"SPAWNFLOW_URL": "http://0.0.0.0:9999"},
        bin_dir=tmp_path / "bin",
    )
    assert "host.docker.internal:9999" in " ".join(cmd)
    assert "/spawnflow/bin:ro" in " ".join(cmd)


def test_llm_query_records_durable_usage(tmp_path: Path) -> None:
    """Built-in `llm_query` tool records its token usage durably into `g.usage()`."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", name="root", task="Classify")

    def handler(msgs: list[Message], n: int) -> LLMResponse:
        # Sub-call from llm_query has a single user message with the prompt
        if len(msgs) == 1 and msgs[0].text == "ping":
            return LLMResponse(
                text="pong", usage=Usage(input_tokens=100, output_tokens=50, cost_usd=0.01)
            )
        if n == 1:
            return _bash(
                'spawnflow call llm_query \'{"prompt": "ping"}\' > out.txt && spawnflow idle'
            )
        return _bash("spawnflow idle")

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
    )
    flow.run(g)

    assert (root.workdir / "out.txt").read_text().strip() == "pong"
    assert g.usage().input_tokens >= 100
    assert g.usage().output_tokens >= 50
    assert g.usage().cost_usd >= 0.01

    # Persists across readonly reopen
    ro = Graph.open(tmp_path / "run", readonly=True)
    assert ro.usage().input_tokens == g.usage().input_tokens
    assert ro.usage().cost_usd == g.usage().cost_usd


def test_spawn_fork_shares_context_and_is_idempotent(tmp_path: Path) -> None:
    """`spawnflow spawn --fork` clones parent context zero-copy, respects MaxDepth, and is idempotent on --key."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", name="root", task="Investigate secret clue")

    seen_child_contexts: list[list[str]] = []

    def handler(msgs: list[Message], n: int) -> LLMResponse:
        texts = [m.text for m in msgs]
        if any("Try hypothesis A" in t for t in texts):
            seen_child_contexts.append(texts)
            return _bash("spawnflow put result/a 'found-with-shared-ctx' && spawnflow idle")
        if n == 1:
            return _bash("echo 'CLUE_42' > clue.txt && cat clue.txt")
        if n == 2:
            # Fork twice with same --key -> idempotent; child inherits turn-1 CLUE_42 in context + clue.txt
            return _bash(
                "spawnflow spawn --fork --key hyp_a --name hyp_a 'Try hypothesis A' "
                "&& spawnflow spawn --fork --key hyp_a --name hyp_a 'Try hypothesis A' "
                "&& spawnflow idle"
            )
        return _bash("spawnflow idle")

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        hooks=[MaxDepth(1)],
    )
    flow.run(g)

    assert len(root.children()) == 1
    child = root.children()[0]
    assert child.name == "hyp_a"
    assert (child.workdir / "clue.txt").read_text().strip() == "CLUE_42"
    assert g.get("result/a") == "found-with-shared-ctx"
    # Child received parent's exact turn-1 tool output ("CLUE_42") in its context!
    assert seen_child_contexts
    assert any("CLUE_42" in t for t in seen_child_contexts[0])
    assert any("Investigate secret clue" in t for t in seen_child_contexts[0])


def test_compact_hook_summarizes_losslessly(tmp_path: Path) -> None:
    """`Compact` summarizes older turns via `llm_query` without splitting tool pairs or losing history."""
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", name="root", task="Long task")

    step_num = 0
    compaction_calls = 0

    def handler(msgs: list[Message], _n: int) -> LLMResponse:
        nonlocal step_num, compaction_calls
        # Compaction llm_query call has a single user message containing indexed transcript lines
        if len(msgs) == 1 and msgs[0].text.startswith("[1] "):
            compaction_calls += 1
            return LLMResponse(
                text="Completed steps 1 and 2 cleanly.",
                usage=Usage(input_tokens=40, output_tokens=15, cost_usd=0.001),
            )
        step_num += 1
        # Verify invariant: no tool message ever appears without a preceding assistant tool_call
        for i, m in enumerate(msgs):
            if m.role == "tool":
                assert i > 0 and msgs[i - 1].role == "assistant" and msgs[i - 1].all_tool_calls
        if step_num <= 4:
            return _bash(f"echo step-{step_num}")
        return _bash("spawnflow idle")

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(handler),
        hooks=[Compact(max_tokens=None, max_messages=5, keep_head=1, keep_recent=2)],
    )
    flow.run(g)

    assert compaction_calls >= 1
    active = root.messages()
    assert active[0].text == "Long task"
    assert any("Completed steps 1 and 2 cleanly." in m.text for m in active)
    # Compacted edit event recorded and full history preserved
    compact_events = [e for e in g.events() if e.kind == "edit" and e.data.get("op") == "compact"]
    assert len(compact_events) >= 1
    assert any(s.op == "compact" for s in root.history)
    # Compaction llm_query usage included in graph usage
    assert g.usage().input_tokens >= 40
