"""Replay documented Claude Code hook payloads over the real pinned Engine."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from spawnflow import AgentProfile, ClaudeCodeHarness, Flow, Graph, LLMResponse
from spawnflow.client.daemon import start_daemon, stop_daemon


@pytest.fixture
def session(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("SPAWNFLOW_") and key != "SPAWNFLOW_DAEMON_HOME":
            monkeypatch.delenv(key)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    graph = tmp_path / "graph"
    meta = start_daemon(graph, workdir=checkout, default_harness_spec="cmd:echo Looks good.")
    env = {
        **os.environ,
        "SPAWNFLOW_URL": meta["url"],
        "SPAWNFLOW_CONTROLLER": meta["controller"],
        "SPAWNFLOW_AGENT_ID": meta["root_agent_id"],
    }
    hooks = Path(__file__).parents[1] / "plugins/claude/hooks/hooks.json"
    registered = json.loads(hooks.read_text())["hooks"]

    def emit(kind, check=True, **event):
        command = registered[kind][0]["hooks"][0]["command"]
        assert command == "spawnflow capture claude"
        payload = {
            "session_id": "host-session",
            "prompt_id": "turn1",
            "hook_event_name": kind,
            "cwd": str(checkout),
            **event,
        }
        return subprocess.run(
            [sys.executable, "-m", "spawnflow.cli.main", "capture", "claude"],
            input=json.dumps(payload),
            env=env,
            text=True,
            capture_output=True,
            check=check,
        )

    try:
        context = emit("UserPromptSubmit", prompt="Keep the public API.")
        assert (
            "spawnflow_spawn"
            in json.loads(context.stdout)["hookSpecificOutput"]["additionalContext"]
        )
        yield checkout, graph, emit, env
    finally:
        stop_daemon(graph)


def _call(name, cid, **args):
    return dict(tool_name=name, tool_use_id=cid, tool_input=args)


def test_plugin_shutdown_then_historical_bash_continuation(session):
    checkout, graph, emit, env = session
    state = checkout / "state"
    state.write_text("broken")
    read = _call("Read", "r1", file_path="state")
    emit("PreToolUse", **read)
    emit("PostToolUse", **read, tool_response=state.read_text())
    emit("PostToolUse", **read, tool_response="broken")  # lost acknowledgement
    conflict = emit("PostToolUse", **read, tool_response="different", check=False)
    assert conflict.returncode and "conflicting" in conflict.stderr
    bash = _call("Bash", "b1", command="printf x >> attempts; exit 1")
    emit("PreToolUse", **bash)
    assert (
        subprocess.run(["bash", "-c", bash["tool_input"]["command"]], cwd=checkout).returncode == 1
    )
    emit("PostToolUseFailure", **bash, error="FAIL case-17")
    edit = _call("Edit", "e1", file_path="state", new_string="future")
    emit("PreToolUse", **edit)
    state.write_text("future")
    emit("PostToolUse", **edit, tool_response="applied")
    spawn = _call("mcp__spawnflow__spawnflow_spawn", "a1", task="Review the fix.", key="review")
    emit("PreToolUse", **spawn)
    launch = {"name": "spawnflow_spawn", "arguments": spawn["tool_input"]}
    wait = {"name": "spawnflow_wait", "arguments": {"timeout": 5}}
    requests = [
        json.dumps(dict(jsonrpc="2.0", id=i, method="tools/call", params=p))
        for i, p in enumerate((launch, launch, wait))
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "spawnflow.cli.main", "mcp"],
        input="\n".join(requests) + "\n",
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=12,
    )
    launched, retry, waited = [
        json.loads(json.loads(line)["result"]["content"][0]["text"])
        for line in proc.stdout.splitlines()
    ]
    assert launched == retry and not waited["timed_out"]
    emit("PostToolUse", **spawn, tool_response=launched)
    emit("Stop", last_assistant_message="Fixed.")
    assert stop_daemon(graph)

    saved = Graph.open(graph)
    root = saved.agent("root")
    (bob,) = root.children()
    assert not bob.meta.get("host_owned") and bob.state == "IDLE"
    assert bob.messages()[0].text == "Review the fix."
    assert bob.last_message.startswith("Looks good.")
    assert root.last_message == "Fixed."
    calls = [tc for m in root.messages() for tc in m.all_tool_calls]
    assert [(c["id"], c["name"]) for c in calls] == [
        ("r1", "Read"),
        ("b1", "bash"),
        ("e1", "Edit"),
        ("a1", "mcp__spawnflow__spawnflow_spawn"),
    ]
    assert root.messages()[-2].outcome["result"]["id"] == bob.id == launched["id"]
    failed = next(n for n in root.history if root.messages(at=n.sha)[-1].call_id == "b1")
    assert root.messages(at=failed.sha)[-1].outcome["status"] == "error"
    assert root.read_file("state", at=failed.sha) == "broken"
    heads = root.head, bob.head
    branch = root.fork(at=failed.sha, profile="internal", task="Repair it.")

    class Model:
        async def complete(self, model, system, messages, tools, *, store):
            assert [t["function"]["name"] for t in tools] == ["bash"]
            assert messages[0].text == "Keep the public API."
            assert any("Read" in m.text and "broken" in m.text for m in messages)
            assert any("FAIL case-17" in m.text for m in messages)
            assert not any(s in repr(messages) for s in ("host-session", "future", "Looks good."))
            return LLMResponse(
                text="", tool_call={"id": "fix", "command": "cat state > copy; spawnflow done"}
            )

    Flow({"internal": AgentProfile(client=Model())}).run(saved)
    assert branch.read_file("copy") == "broken"
    assert branch.read_file("attempts") == "x"
    assert state.read_text() == "future" and not (checkout / "copy").exists()
    assert (root.head, bob.head) == heads


def test_plugin_stop_is_one_turn_and_keeps_reported_usage(session):
    checkout, graph, emit, _ = session
    (checkout / "state").write_text("broken")
    read = _call("Read", "r1", file_path="state")
    emit("PreToolUse", **read)
    emit("PostToolUse", **read, tool_response="broken")
    emit(
        "Stop",
        last_assistant_message="done",
        usage={
            "input_tokens": 11,
            "output_tokens": 4,
            "cache_read_input_tokens": 20,
            "total_cost_usd": 0.3,
        },
    )
    assert stop_daemon(graph)
    root = Graph.open(graph).agent("root")
    assert root.steps == 2 and root.turns == 1
    assert root.usage.input_tokens == 11 and root.usage.output_tokens == 4
    assert root.usage.cached_tokens == 20 and root.usage.cost_usd == 0.3
    assert root.usage.total_tokens == 15


def test_parallel_hooks_and_interrupted_capture(session):
    _, graph, emit, _ = session
    first = _call("Read", "a", file_path="one")
    second = _call("Read", "b", file_path="two")
    emit("PreToolUse", **first)
    emit("PreToolUse", **second)
    emit("PostToolUse", **second, tool_response="2")
    assert Graph.open(graph, readonly=True).agent("root").steps == 0
    emit("PostToolUse", **first, tool_response="1")
    emit("PreToolUse", **_call("Edit", "lost", file_path="one"))
    assert stop_daemon(graph)

    root = Graph.open(graph).agent("root")
    batch, interrupted = [n for n in root.history if n.op == "step"]
    assert [(m.call_id, m.text) for m in root.messages(at=batch.sha)[-2:]] == [
        ("a", "1"),
        ("b", "2"),
    ]
    assert "lost" in str(interrupted.meta["gaps"])
    with pytest.raises(ValueError, match="Capture gap"):
        root.fork(at=interrupted.sha)
    assert root.fork(at=batch.sha).head.parent == batch.sha


def test_native_delegation_denied_without_launch_or_pending_calls(session):
    _, graph, emit, _ = session
    before = Graph.open(graph, readonly=True).agent("root").head
    for name in ("Agent", "Task", "TeamCreate", "TeamDelete", "SendMessage"):
        result = emit("PreToolUse", **_call(name, "a", prompt="Inspect state."))
        decision = json.loads(result.stdout)["hookSpecificOutput"]
        assert decision["permissionDecision"] == "deny"
        assert "spawnflow spawn" in decision["permissionDecisionReason"]
    root = Graph.open(graph, readonly=True).agent("root")
    assert not root.children() and not root.meta.get("pending_calls") and root.head == before
    # An unexpected child event cannot be converted into a graph launch.
    assert emit("SubagentStart", agent_id="reviewer", check=False).returncode
    assert stop_daemon(graph)
    root = Graph.open(graph).agent("root")
    assert not root.children() and root.head.meta["gaps"]
    # The hook is local, so denial doesn't depend on a successful HTTP request.
    offline = emit("PreToolUse", **_call("Agent", "b", prompt="Try again."))
    assert json.loads(offline.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_managed_native_child_is_a_gap_not_a_mirrored_agent(tmp_path):
    def event(role, parent=None, **block):
        return dict(type=role, parent_tool_use_id=parent, message={"content": [block]})

    events = [
        event(
            "assistant", type="tool_use", name="Agent", id="a", input={"prompt": "Inspect state."}
        ),
        event("assistant", "a", type="tool_use", name="Read", id="r", input={"file_path": "state"}),
        event("user", "a", type="tool_result", tool_use_id="r", content="broken"),
        event("assistant", "a", type="text", text="Needs repair."),
        event("user", type="tool_result", tool_use_id="a", content="Needs repair."),
        {"type": "result", "result": "Reviewed."},
    ]
    cli = tmp_path / "claude"
    cli.write_text(
        "#!/usr/bin/env python3\n" + "".join(f"print({json.dumps(e)!r})\n" for e in events)
    )
    cli.chmod(0o755)
    g = Graph.open(tmp_path / "managed")
    parent = g.spawn("cc", "Keep the public API.")
    (parent.workdir / "state").write_text("broken")
    Flow({"cc": AgentProfile(harness=ClaudeCodeHarness(executable=str(cli)))}).run(g)

    assert not parent.children()
    assert not any("Needs repair." in m.text for m in parent.messages())
    assert "native delegation" in str(parent.head.meta["gaps"])
    with pytest.raises(ValueError, match="Capture gap"):
        parent.fork(at=parent.head.sha)
