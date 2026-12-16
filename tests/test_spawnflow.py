"""Comprehensive offline tests for the spawnflow v2 Graph State Machine, Stream, Hooks, KV & Bridge."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from spawnflow import (
    ACPHarness,
    AgentProfile,
    AutoResume,
    Budget,
    CadenceWake,
    ClaudeCodeHarness,
    CodexHarness,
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
    bundled_skill_dir,
    discover_skills,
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


def test_self_replication_idempotent_key_and_send_wake(tmp_path: Path) -> None:
    """Agent spawns another with --key (idempotent), sleeps IDLE, and wakes via `spawnflow send`."""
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
        return _bash("spawnflow put child/out 42 && spawnflow send lead 'done' && spawnflow idle")

    flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=ScriptedLLM(handler))
    flow.run(g)

    assert len(lead.children()) == 1
    assert lead_turns == 2
    assert child_turns == 1
    assert g.get("lead/done") == "yes"


def test_commit_step_preserves_mid_step_messages(tmp_path: Path) -> None:
    """Messages injected mid-step stay after the committed step and keep the agent RUNNING."""
    g = Graph.open(tmp_path / "run")
    a = g.spawn("worker", name="alice", task="Initial")
    base_count = len(a.head.message_shas)

    # Another agent sends a message while alice is mid-step
    a.inject("urgent mail", reason="send")
    assert len(a.head.message_shas) == base_count + 1

    # Alice finishes her step and wants IDLE, but mid-step mail must keep her RUNNING
    from spawnflow.graph import _store_message

    a_sha = _store_message(g.store, "assistant", "finished turn 1")
    a.commit_step([a_sha], base_msg_count=base_count, wants_idle=True)

    assert a.state == NodeState.RUNNING
    msgs = a.messages()
    assert [m.role for m in msgs] == ["user", "assistant", "user"]
    assert msgs[-1].text == "urgent mail"

    # Next turn sees the mail and cleanly transitions to IDLE when no new mail arrives
    base_count_2 = len(a.head.message_shas)
    a_sha_2 = _store_message(g.store, "assistant", "handled urgent mail")
    a.commit_step([a_sha_2], base_msg_count=base_count_2, wants_idle=True)
    assert a.state == NodeState.IDLE
    assert a.steps == 2


def test_done_state_is_terminal_and_blocks_send_and_watch(tmp_path: Path) -> None:
    """`spawnflow done` transitions to terminal DONE; send/watch cannot wake a DONE node."""
    g = Graph.open(tmp_path / "run")
    alice = g.spawn("worker", name="alice", task="Finish permanently")
    bob = g.spawn("worker", name="bob", task="Try messaging alice")

    def handler(msgs: list[Message], _n: int) -> LLMResponse:
        if "Finish permanently" in msgs[0].text:
            return _bash("spawnflow watch alerts/ && spawnflow put ready/alice 1 && spawnflow done")
        return _bash(
            "spawnflow put alerts/ping hi && (spawnflow send alice hi || true) && spawnflow done"
        )

    flow = Flow(profiles={"worker": AgentProfile(model="scripted")}, llm=ScriptedLLM(handler))
    flow.run(g)

    assert alice.state == NodeState.DONE
    assert bob.state == NodeState.DONE
    assert alice.steps == 1
    assert len(alice.nodes) >= 2
    assert g.agents(state=NodeState.DONE) == [alice, bob] or set(
        a.id for a in g.agents(state=NodeState.DONE)
    ) == {alice.id, bob.id}
    with pytest.raises(ValueError, match="DONE"):
        alice.inject("late message", reason="send")


def test_kv_list_marks_new_entries_per_reader_and_auto_resume_breaker(tmp_path: Path) -> None:
    """`g.list(prefix, reader=...)` flags unread posts with `new=True`; AutoResume breaks fast loops."""
    g = Graph.open(tmp_path / "run")
    a = g.spawn("worker", name="agent_0", task="Post")
    b = g.spawn("worker", name="agent_1", task="Read")

    g.put("forum/", "Title 1\nbody 1", author=a.id)
    first_read = g.list("forum/", reader=b.id)
    assert len(first_read) == 1 and first_read[0]["new"] is True

    # Reading again with no new posts marks it seen
    second_read = g.list("forum/", reader=b.id)
    assert len(second_read) == 1 and second_read[0]["new"] is False

    # A new post from agent_0 is flagged NEW for agent_1, while agent_0's own post is not NEW for agent_0
    g.put("forum/", "Title 2\nbody 2", author=a.id)
    third_read = g.list("forum/", reader=b.id)
    assert [e["new"] for e in third_read] == [False, True]
    own_read = g.list("forum/", reader=a.id)
    assert [e["new"] for e in own_read] == [False, False]

    # AutoResume fast-turn breaker stops a wedged agent after max_fast_turns
    g2 = Graph.open(tmp_path / "run2")
    w = g2.spawn("worker", name="wedged", task="Loop")
    turns = 0

    def fast_handler(_msgs: list[Message], _n: int) -> LLMResponse:
        nonlocal turns
        turns += 1
        return _bash("spawnflow idle")

    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted")},
        llm=ScriptedLLM(fast_handler),
        hooks=[AutoResume(max_fast_turns=3, fast_turn_seconds=60.0)],
    )
    flow.run(g2)
    assert w.state == NodeState.IDLE
    assert turns == 4  # initial + 3 fast resumes, then breaker stops it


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


def test_skills_discovery_and_profile_injection(tmp_path: Path) -> None:
    """`AgentProfile(skills=...)` discovers SKILL.md files and injects progressive-disclosure catalog."""
    skills_dir = tmp_path / "my_skills"
    s1 = skills_dir / "code-review"
    s1.mkdir(parents=True)
    (s1 / "SKILL.md").write_text(
        "---\n"
        "name: code-review\n"
        "description: Review Python diffs for correctness and edge cases.\n"
        "---\n\n"
        "# Secret Body\n"
        "SECRET_TOKEN_999\n",
        encoding="utf-8",
    )
    s2 = tmp_path / "single" / "SKILL.md"
    s2.parent.mkdir(parents=True)
    s2.write_text(
        "---\n"
        "name: deploy\n"
        "description: >\n"
        "  Ship releases safely\n"
        "  with rollback checks.\n"
        "---\n\nBody.\n",
        encoding="utf-8",
    )

    found = discover_skills([skills_dir, s2, s1])  # s1 duplicate should be deduplicated
    assert [s.name for s in found] == ["code-review", "deploy"]
    assert "rollback checks" in found[1].description

    # Verify progressive disclosure: catalog in system prompt, NOT the secret body
    seen_systems: list[str] = []

    class CapturingLLM(ScriptedLLM):
        async def complete(self, model, system, messages, tools, *, store):
            seen_systems.append(system)
            return await super().complete(model, system, messages, tools, store=store)

    g = Graph.open(tmp_path / "run")
    g.spawn("worker", name="root", task="Check skills")
    flow = Flow(
        profiles={"worker": AgentProfile(model="scripted", skills=[skills_dir, s2])},
        llm=CapturingLLM(lambda _msgs, _n: _bash("spawnflow idle")),
    )
    flow.run(g)

    assert seen_systems
    sys_prompt = seen_systems[0]
    assert "<available_skills>" in sys_prompt
    assert "`code-review`" in sys_prompt
    assert "`deploy`" in sys_prompt
    assert "SECRET_TOKEN_999" not in sys_prompt


def test_bundled_spawnflow_skill_and_cli() -> None:
    """Bundled `spawnflow` skill exists, parses cleanly, and `spawnflow skill path` returns it."""
    import subprocess
    import sys

    sdir = bundled_skill_dir()
    assert (sdir / "SKILL.md").is_file()
    skills = discover_skills([sdir])
    assert len(skills) == 1
    assert skills[0].name == "spawnflow"
    assert "spawnflow" in skills[0].description

    res = subprocess.run(
        [sys.executable, "-m", "spawnflow.cli.main", "skill", "path"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(res.stdout.strip()).resolve() == sdir.resolve()


def test_claude_code_harness_turn_and_resume(tmp_path: Path) -> None:
    """`ClaudeCodeHarness` injects CLI env, records incremental cost on `--resume`, and passes `--max-budget-usd`."""
    fake_claude = tmp_path / "fake_claude.py"
    fake_claude.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "resumed = '--resume' in args\n"
        "assert '--max-budget-usd' in args\n"
        "cap = args[args.index('--max-budget-usd') + 1]\n"
        "key = 'claude/turn2' if resumed else 'claude/turn1'\n"
        "subprocess.run(['spawnflow', 'put', key, cap], stdout=subprocess.DEVNULL, check=True)\n"
        "if not resumed:\n"
        "    print(json.dumps({'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'Checking files'}, {'type': 'tool_use', 'id': 'tu_1', 'name': 'Bash', 'input': {'command': 'echo hi > note.txt'}}]}}), flush=True)\n"
        "    open('note.txt', 'w').write('hi\\n')\n"
        "    print(json.dumps({'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': 'tu_1', 'content': 'ok'}]}}), flush=True)\n"
        "print(json.dumps({\n"
        "    'type': 'result',\n"
        "    'session_id': 'sess_123',\n"
        "    'result': 'resumed-ok' if resumed else 'first-ok',\n"
        "    # Claude CLI returns CUMULATIVE session total_cost_usd on --resume\n"
        "    'total_cost_usd': 0.05 if resumed else 0.02,\n"
        "    'usage': {'input_tokens': 120, 'output_tokens': 30, 'cache_read_input_tokens': 10},\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)

    g = Graph.open(tmp_path / "run")
    root = g.spawn("cc", name="lead", task="Build feature")
    seen_tools: list[str] = []
    flow = Flow(
        profiles={
            "cc": AgentProfile(
                harness=ClaudeCodeHarness(executable=str(fake_claude), max_budget_usd=1.25)
            )
        },
    )
    flow.run(
        g,
        consumers=[
            lambda ev, _g: (
                seen_tools.append(str(ev.data.get("command", "")))
                if ev.kind == "tool_start"
                else None
            )
        ],
    )

    assert g.get("claude/turn1") == "1.2500"
    assert root.meta["claude_session_id"] == "sess_123"
    assert root.meta["claude_session_cost_usd"] == pytest.approx(0.02)
    assert root.last_message == "first-ok"
    assert root.state == NodeState.IDLE
    assert seen_tools == ["echo hi > note.txt"]
    assert sum(1 for n in root.nodes if n.op == "step") == 2
    assert root.read_file("note.txt") == "hi\n"
    assert g.usage().input_tokens == 120
    assert g.usage().cost_usd == pytest.approx(0.02)

    # Wake with a follow-up message -> driver passes --resume sess_123 and commits only delta (0.03)
    root.inject("Now add tests")
    flow.run(g)
    assert g.get("claude/turn2") == "1.2500"
    assert root.last_message == "resumed-ok"
    assert root.meta["claude_session_cost_usd"] == pytest.approx(0.05)
    assert g.usage().input_tokens == 240
    assert g.usage().cost_usd == pytest.approx(0.05)


def test_codex_harness_turn_and_resume(tmp_path: Path) -> None:
    """`CodexHarness` parses JSONL events, persists thread_id, and resumes via `codex exec resume`."""
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "resumed = len(args) >= 2 and args[1] == 'resume'\n"
        "subprocess.run(['spawnflow', 'put', 'codex/' + ('t2' if resumed else 't1'), 'yes'], check=True)\n"
        "if not resumed:\n"
        "    print(json.dumps({'type': 'thread.started', 'thread_id': 'thr_99'}))\n"
        "    print(json.dumps({'type': 'item.started', 'item': {'type': 'command_execution', 'command': 'pytest -q'}}))\n"
        "    print(json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'pytest -q', 'aggregated_output': '1 passed', 'exit_code': 0}}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'codex-t2' if resumed else 'codex-t1'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 80, 'output_tokens': 20, 'cached_input_tokens': 5}}))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    g = Graph.open(tmp_path / "run")
    root = g.spawn("cx", name="coder", task="Fix bug")
    flow = Flow(
        profiles={"cx": AgentProfile(harness=CodexHarness(executable=str(fake_codex)))},
    )
    flow.run(g)

    assert g.get("codex/t1") == "yes"
    assert root.meta["codex_thread_id"] == "thr_99"
    assert root.last_message == "codex-t1"
    assert g.usage().input_tokens == 80

    root.inject("Verify fix")
    flow.run(g)
    assert g.get("codex/t2") == "yes"
    assert root.last_message == "codex-t2"


def test_acp_harness_jsonrpc_handshake_and_prompt(tmp_path: Path) -> None:
    """`ACPHarness` speaks JSON-RPC 2.0 (initialize, session/new, session/prompt, updates, permission)."""
    import sys

    fake_acp = tmp_path / "fake_acp.py"
    fake_acp.write_text(
        "import json, subprocess, sys\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    mid, method = msg.get('id'), msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'sessionId': 'acp_s1'}}), flush=True)\n"
        "    elif method == 'session/prompt':\n"
        "        prompt = msg['params']['prompt'][0]['text']\n"
        "        assert prompt.count('spawnflow --help') == 1\n"
        "        print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'update':{'content':{'type':'text','text':prompt.split('Task:\\n')[-1] + ': '}}}}), flush=True)\n"
        "        # Request permission from client, then run spawnflow put and stream chunks\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': 99, 'method': 'session/request_permission', 'params': {'options': [{'optionId': 'allow_once', 'kind': 'allow_once'}]}}), flush=True)\n"
        "        perm = json.loads(sys.stdin.readline())\n"
        "        assert perm['result']['outcome']['optionId'] == 'allow_once'\n"
        "        subprocess.run(['spawnflow', 'put', 'acp/done', 'true'], stdout=subprocess.DEVNULL, check=True)\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'content': {'type': 'text', 'text': 'hello '}}}}), flush=True)\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {'content': {'type': 'text', 'text': 'acp'}}}}), flush=True)\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {'stopReason': 'end_turn'}}), flush=True)\n",
        encoding="utf-8",
    )

    g = Graph.open(tmp_path / "run")
    root = g.spawn("acp", name="universal", task="Run via ACP")
    flow = Flow(
        profiles={"acp": AgentProfile(harness=ACPHarness([sys.executable, str(fake_acp)]))},
    )
    flow.run(g)

    assert g.get("acp/done") == "true"
    assert root.meta["acp_session_id"] == "acp_s1"
    assert root.last_message == "Run via ACP: hello acp"
    root.inject("Another task")
    flow.run(g)
    assert root.last_message == "Another task: hello acp"


def test_spawnflow_exec_records_node_and_snapshot(tmp_path: Path) -> None:
    """The native stream owns the outer call; nested exec must not append it twice."""
    fake_cli = tmp_path / "fake_exec_cli.py"
    fake_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess\n"
        "cmd = 'echo recorded >> out.txt && echo done'\n"
        "tool = dict(type='tool_use', name='Bash', id='outer', input={'command': f'spawnflow exec \"{cmd}\"'})\n"
        "print(json.dumps(dict(type='assistant', message=dict(content=[tool]))))\n"
        "res = subprocess.run(['spawnflow', 'exec', cmd], capture_output=True, text=True, check=True)\n"
        "assert res.stdout.strip() == 'done'\n"
        "result = dict(type='tool_result', tool_use_id='outer', content=res.stdout)\n"
        "print(json.dumps(dict(type='user', message=dict(content=[result]))))\n"
        "print(json.dumps({'type': 'result', 'session_id': 's_exec', 'result': 'exec-ok', 'total_cost_usd': 0.01, 'usage': {'input_tokens': 10, 'output_tokens': 5}}))\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)

    g = Graph.open(tmp_path / "run")
    root = g.spawn("cc", name="worker", task="Run via exec")
    flow = Flow(
        profiles={"cc": AgentProfile(harness=ClaudeCodeHarness(executable=str(fake_cli)))},
    )
    flow.run(g)

    assert root.last_message == "exec-ok"
    step_nodes = [n for n in root.nodes if n.op == "step"]
    assert len(step_nodes) == 2
    assert root.messages(at=step_nodes[0].sha)[-1].call_id == "outer"
    assert root.read_file("out.txt", at=step_nodes[0].sha) == "recorded\n"


def test_standalone_server_and_remote_worker_with_sse(tmp_path: Path) -> None:
    """Standalone `Server` + independent HTTP `Worker` + SSE `/events` work with zero `Flow`."""
    import json
    import urllib.request

    from spawnflow import Server, TurnContext, TurnResult, Worker

    class _RemoteHarness:
        async def step(self, ctx: TurnContext) -> TurnResult:
            ctx.emit_tool_start("echo remote")
            ctx.record_node("echo remote", "remote\n", "running remotely")
            ctx.set_meta(ran_on="remote-worker")
            return TurnResult(
                text="remote-done",
                usage=Usage(input_tokens=50, output_tokens=10, cost_usd=0.005),
                wants_idle=True,
                idle_reason="turn_done",
            )

    g = Graph.open(tmp_path / "cluster-run")
    root = g.spawn("gpu", "Run remote experiment", name="exp1")

    with Server(g, host="127.0.0.1", port=0) as srv:
        worker = Worker(srv.url, {"gpu": _RemoteHarness()})
        did_work = asyncio.run(worker.run_one())
        assert did_work is True
        assert asyncio.run(worker.run_one()) is False

        # Verify health endpoint
        with urllib.request.urlopen(f"{srv.url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["running"] == 0

    assert root.state == NodeState.IDLE
    assert root.last_message == "remote-done"
    assert root.meta["ran_on"] == "remote-worker"
    assert sum(1 for n in root.nodes if n.op == "step") == 2
    assert g.usage().cost_usd == pytest.approx(0.005)


def test_graph_svg_step_svg_and_timeline(tmp_path: Path) -> None:
    """`timeline`, `graph_svg`, and `step_svg` render any saved `Graph` cleanly with stdlib."""
    from spawnflow import graph_svg, step_svg, timeline

    g = Graph.open(tmp_path / "viz")
    lead = g.spawn("lead", "Coordinate", name="lead")
    lead.record("echo hi", "hi\n", snapshot_workdir=False)
    child = g.spawn("worker", "Subtask", name="worker_0", parent=lead)
    child.record("echo done", "done\n", snapshot_workdir=False)
    g.put("answer/final", "42", author=child.id)
    child.set_done()
    lead.set_done()

    entries = timeline(g)
    assert len(entries) >= 6
    svg = graph_svg(g)
    assert "<svg" in svg and "lead" in svg and "worker_0" in svg and "answer/final" in svg
    s0 = step_svg(g, 2)
    assert "<svg" in s0 and "step 3/" in s0


def test_llm_query_resolves_harness_model_and_byom_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`llm_query` falls back to `harness.model`, and `build_client` honors `ANTHROPIC_BASE_URL`."""
    from spawnflow.harness.claude import ClaudeCodeHarness
    from spawnflow.harness.llm import OpenAIClient, build_client

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://byom.example.test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unused")

    client = build_client("qwen4-35b-a3b")
    assert isinstance(client, OpenAIClient)
    assert client.api == "chat"
    assert str(client._client.base_url).rstrip("/") == "https://byom.example.test/v1"

    seen_models: list[str] = []

    class _CaptureLLM:
        async def complete(self, model, system, messages, tools, *, store):
            seen_models.append(model)
            return LLMResponse(text="ok", usage=Usage(input_tokens=5, output_tokens=2))

    flow = Flow(
        profiles={"peer": AgentProfile(harness=ClaudeCodeHarness(model="qwen4-35b-a3b"))},
        llm=_CaptureLLM(),
    )
    out = asyncio.run(flow.llm_query("ping"))
    assert out == "ok"
    assert seen_models == ["qwen4-35b-a3b"]


def test_compact_skips_external_cli_harness(tmp_path: Path) -> None:
    """`Compact` no-ops on external CLI harnesses that manage their own session compaction."""
    from spawnflow.harness.claude import ClaudeCodeHarness

    g = Graph.open(tmp_path / "ext_compact")
    root = g.spawn("peer", name="root", task="Long task")
    for i in range(8):
        root.record(f"echo {i}", f"{i}\n", snapshot_workdir=False)

    called = False

    class _FailLLM:
        async def complete(self, *args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("Compact should skip external CLI harnesses by default")

    flow = Flow(
        profiles={"peer": AgentProfile(harness=ClaudeCodeHarness(model="qwen4-35b-a3b"))},
        llm=_FailLLM(),
    )
    hook = Compact(max_tokens=None, max_messages=3, keep_head=1, keep_recent=2)
    asyncio.run(hook.before_step(flow, root))
    assert not called


def test_external_harness_preserves_custom_profile_system() -> None:
    """Legacy strings are literal instructions, not markers to split on."""
    from spawnflow import DEFAULT_PROMPT, ShellHarness

    text = (
        "You are an autonomous coding agent with a single tool: `bash`.\n"
        "Custom peer prompt with forum/ and graph. Avoid writing brittle keyword heuristics.\n"
        "Extra peer rules. <available_skills>"
    )
    profile = AgentProfile(harness=ShellHarness.codex(), system=DEFAULT_PROMPT + text)
    preview = profile.preview_prompt("Solve the task.")
    assert preview.prompt.count(text) == 1
    assert preview.prompt.endswith("Task:\nSolve the task.")
    assert "spawnflow --help" in preview.instructions
    assert "spawnflow watch" not in preview.instructions
