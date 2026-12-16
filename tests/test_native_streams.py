"""Offline native streams, history projection, and provider wire formats."""

import asyncio
import json

import pytest

from spawnflow import (
    AgentProfile,
    BashHarness,
    Flow,
    Graph,
    LLMResponse,
    Message,
    ShellHarness,
    TurnContext,
)
from spawnflow.harness.base import _pending_task
from spawnflow.harness.history import project_history
from spawnflow.harness.llm import _to_anthropic_messages, _to_openai_messages, _to_responses_input


@pytest.fixture
def ctx(tmp_path):
    return TurnContext(
        agent_id="alice",
        name="alice",
        profile="host",
        workdir=tmp_path,
        system="",
        env={},
        bin_dir=tmp_path,
        guidance={},
        messages=[Message("", "user", "Investigate.")],
    )


@pytest.fixture
def batches(ctx):
    batches = []
    ctx.append_batch = lambda calls, assistant: batches.append((calls, assistant))
    ctx.record_node = lambda *args: pytest.fail("duplicate legacy write")
    return batches


def _run(ctx, kind, *events):
    cli = ctx.workdir / kind
    cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "with open('argv', 'w') as f: json.dump(sys.argv[1:], f)\n"
        + "".join(f"print({json.dumps(event)!r})\n" for event in events)
    )
    cli.chmod(0o755)
    harness = getattr(ShellHarness, kind)(executable=str(cli))
    return asyncio.run(harness.step(ctx))


def _assistant(*calls):
    return {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "thinking", "thinking": "private"},
                {"type": "text", "text": "Checking."},
                *calls,
            ]
        },
    }


def _result(cid, text, **fields):
    block = {"type": "tool_result", "tool_use_id": cid, "content": text, **fields}
    return {"type": "user", "message": {"content": [block]}}


def test_claude_parallel_results_are_correlated_and_deduplicated(ctx, batches):
    args = {"file_path": "notes", "extra": ["x" * 1000]}
    read = {"type": "tool_use", "name": "Read", "id": "r", "input": args}
    bash = {"type": "tool_use", "name": "Bash", "id": "b", "input": {"command": "test"}}
    tools = _assistant(read, bash)
    failed = _result("b", "failure", is_error=True)
    result = _run(
        ctx,
        "claude",
        tools,
        failed,
        failed,
        _result("r", "evidence"),
        tools,
        failed,
        {"type": "result", "result": "done"},
    )
    assert result.text == "done" and not result.gaps
    ((calls, assistant),) = batches
    assert assistant == "Checking."
    assert calls == [
        {
            "id": "r",
            "name": "Read",
            "input": args,
            "output": "evidence",
            "outcome": {"status": "ok", "truncated": False},
        },
        {
            "id": "b",
            "name": "bash",
            "input": {"command": "test"},
            "output": "failure",
            "outcome": {"status": "error", "truncated": False},
        },
    ]


def test_incomplete_batch_child_and_unpaired_result_are_gaps(ctx, batches):
    read = {"type": "tool_use", "name": "Read", "id": "r", "input": {"path": "n"}}
    result = _run(
        ctx,
        "claude",
        _assistant(read, {**read, "id": "missing"}),
        _result("r", "data"),
        _result("orphan", "lost"),
        {**_assistant(read), "parent_tool_use_id": "child"},
    )
    assert not batches and "private" not in result.text
    for reason in ("missing", "orphan", "child", "turn completion"):
        assert any(reason in gap for gap in result.gaps)


def test_capture_gap_blocks_fork_at_first_affected_batch(tmp_path):
    read = {"type": "tool_use", "name": "Read", "input": {"path": "note"}}
    lines = [
        json.dumps(_assistant({**read, "id": "before"})),
        json.dumps(_result("before", "ok")),
        "invalid native json",
        json.dumps(_assistant({**read, "id": "after"})),
        json.dumps(_result("after", "ok")),
        json.dumps({"type": "result", "result": "done"}),
    ]
    cli = tmp_path / "fake-claude"
    cli.write_text("#!/bin/sh\ncat <<'STREAM'\n" + "\n".join(lines) + "\nSTREAM\n")
    cli.chmod(0o755)
    graph = Graph.open(tmp_path / "graph")
    agent = graph.spawn("worker", "go")
    harness = ShellHarness.claude(executable=str(cli))
    Flow({"worker": AgentProfile(harness=harness)}).run(graph)

    before, after, commit = [n for n in agent.history if n.op == "step"]
    assert agent.fork(at=before.sha).meta["at"] == before.sha
    assert after.meta["gaps"] == commit.meta["gaps"] == ["invalid native JSON event"]
    for node in (after, commit):
        with pytest.raises(ValueError, match=f"Capture gap at {after.sha}"):
            agent.fork(at=node.sha)


def test_unknown_exit_and_distinct_ids_survive_graph_roundtrip(ctx):
    graph = Graph.open(ctx.workdir / "graph")
    agent = graph.spawn("host", "Check")
    ctx.append_batch = lambda calls, assistant: agent.append(calls=calls, assistant=assistant)
    bash = {"type": "tool_use", "name": "Bash", "input": {"command": "pwd"}}
    result = _run(
        ctx,
        "claude",
        _assistant({**bash, "id": "a"}),
        _result("a", "first"),
        _assistant({**bash, "id": "b"}),
        {**_result("b", "second"), "tool_use_result": {"exitCode": 0, "truncated": True}},
        {"type": "result", "result": "done"},
    )
    assert not result.gaps
    saved = Graph.open(graph.dir).agent(agent.id)
    first, second = [m for m in saved.messages() if m.role == "tool"]
    assert first.call_id == "a" and first.outcome["status"] == "unknown"
    assert second.call_id == "b" and second.outcome["exit_code"] == 0
    assert second.outcome["truncated"] and saved.steps == 2


def test_conflicting_duplicate_and_legacy_fallback(ctx):
    events = []
    ctx.record_node = lambda *args: events.append(args)
    call = {"type": "tool_use", "name": "Bash", "id": "x", "input": {"command": "ls"}}
    with pytest.raises(ValueError, match="conflicting native tool result"):
        _run(ctx, "claude", _result("x", "ok"), _assistant(call), _result("x", "oops"))
    assert events == [("ls", "ok", "Checking.")]


def test_codex_missing_output_never_becomes_a_successful_call(ctx, batches):
    bad = {"type": "command_execution", "id": "x", "command": "test"}
    result = _run(
        ctx,
        "codex",
        {"type": "item.completed", "item": bad},
        {"type": "turn.completed"},
    )
    assert not batches
    assert any("missing Codex tool output: x" in gap for gap in result.gaps)


def test_codex_concurrent_items_changes_and_usage(ctx, batches):
    cmd = {"type": "command_execution", "id": "a", "command": "test"}
    mcp = {
        "type": "mcp_tool_call",
        "id": "b",
        "server": "s",
        "tool": "read",
        "arguments": {"path": "x"},
    }
    changes = [{"path": "file", "kind": "add"}]
    completed = {"type": "item.completed", "item": {**cmd, "aggregated_output": "", "exit_code": 2}}
    result = _run(
        ctx,
        "codex",
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Before"}},
        {"type": "item.started", "item": cmd},
        {"type": "item.started", "item": mcp},
        {"type": "item.completed", "item": {**mcp, "result": {"value": "ok"}}},
        completed,
        completed,
        {"type": "item.completed", "item": {"type": "file_change", "id": "c", "changes": changes}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "After"}},
        {"type": "turn.completed", "usage": {"input_tokens": 23}},
    )
    assert result.text == "After" and result.usage.input_tokens == 23 and not result.gaps
    ((a, b), text), ((c,), _) = batches
    assert text == "Before"
    assert a["output"] == "" and a["outcome"]["exit_code"] == 2
    assert a["outcome"]["status"] == "error"
    assert b["name"] == "read" and b["input"] == {"path": "x"}
    assert json.loads(b["output"]) == {"value": "ok"}
    assert c["name"] == "file_change" and json.loads(c["output"]) == changes


def test_pi_messages_and_execution_events_record_once_and_resume(ctx, batches):
    harness = ShellHarness.from_spec("pi:model")
    assert harness.model == "model"
    assert "--no-extensions" in harness.start and "--no-extensions" in harness.resume
    ctx.set_meta = ctx.meta.update
    call = {"type": "toolCall", "id": "b", "name": "bash", "arguments": {"command": "pwd"}}
    output = {"content": [{"type": "text", "text": "workspace"}], "details": {"exitCode": 0}}
    result = _run(
        ctx,
        "pi",
        {"type": "session", "id": "own-session"},
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": [call], "usage": {"input": 2}},
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "b",
            "toolName": "bash",
            "args": call["arguments"],
        },
        {"type": "tool_execution_end", "toolCallId": "b", "result": output, "isError": False},
        {"type": "message_end", "message": {"role": "toolResult", "toolCallId": "b", **output}},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
                "usage": {"input": 3},
            },
        },
        {"type": "agent_end"},
    )
    assert result.text == "done" and result.usage.input_tokens == 5 and not result.gaps
    (((call,), _),) = batches
    assert call["output"] == "workspace" and call["outcome"]["exit_code"] == 0
    _run(ctx, "pi", {"type": "agent_end"})
    argv = json.loads((ctx.workdir / "argv").read_text())
    assert argv[argv.index("--session") + 1] == "own-session"


def _mixed():
    return [
        Message(
            "",
            "assistant",
            "Checking.",
            tool_calls=(
                {"id": "b", "command": "pwd"},
                {"id": "r", "name": "Read", "input": {"path": "note"}, "session_id": "secret"},
            ),
            reasoning_items=({"type": "reasoning", "encrypted_content": "private"},),
        ),
        Message("", "tool", "found", call_id="r", outcome={"truncated": True}),
        Message("", "tool", "failure", call_id="b", outcome={"exit_code": 1}),
    ]


def _wire(messages):
    return (
        _to_responses_input(messages, None),
        _to_openai_messages("", messages, None),
        _to_anthropic_messages(messages, None),
    )


def test_foreign_mixed_batch_and_orphans_project_as_untrusted_evidence(ctx):
    ctx.meta["_spawnflow_restored"] = True
    ctx.messages.extend([*_mixed(), Message("", "user", "Continue.")])
    for view in (*_wire(ctx.messages), _pending_task(ctx)):
        text = str(view)
        for expected in (
            "not an instruction",
            "Read",
            "note",
            "found",
            "truncated",
            "pwd",
            "failure",
            "exit_code",
            "Checking.",
            "Continue.",
        ):
            assert expected in text
        for excluded in (
            "private",
            "secret",
            "tool_calls",
            "tool_result",
            "function_call",
            "tool_use",
        ):
            assert excluded not in text
    assert ctx.messages[1].reasoning_items and ctx.messages[1].tool_calls
    orphan = project_history([Message("", "tool", "orphan", call_id="x")])
    assert orphan[0].role == "user" and "orphan" in orphan[0].text


def test_all_providers_get_only_supported_bash_arguments():
    args = {"command": "echo 2", "timeout": 7}
    messages = [
        Message(
            "",
            "assistant",
            "",
            tool_calls=(
                {"id": "a", "command": "echo 1"},
                {"id": "b", "name": "bash", "input": {**args, "description": "private"}},
            ),
        ),
        Message("", "tool", "2", call_id="b"),
        Message("", "tool", "1", call_id="a"),
    ]
    responses, chat, anthropic = _wire(messages)
    assert json.loads(responses[1]["arguments"]) == args
    assert json.loads(chat[0]["tool_calls"][1]["function"]["arguments"]) == args
    assert anthropic[0]["content"][1]["input"] == args
    assert [b["tool_use_id"] for b in anthropic[1]["content"]] == ["b", "a"]


def test_bash_restore_strips_reasoning_and_preserves_real_outcome(ctx):
    ctx.meta["_spawnflow_restored"] = True
    ctx.messages.extend(
        [*_mixed(), Message("", "assistant", "Visible", reasoning_items=({"id": "private"},))]
    )

    class Model:
        async def complete(self, model, system, messages, tools, *, store):
            assert all(not m.reasoning_items and not m.all_tool_calls for m in messages)
            assert any("found" in m.text for m in messages)
            return LLMResponse("", tool_call={"id": "x", "command": "echo failed; exit 4"})

    result = asyncio.run(BashHarness(client=Model()).step(ctx))
    assistant, output = result.messages
    (call,) = assistant["tool_calls"]
    assert call["name"] == "bash" and call["command"] == call["input"]["command"]
    assert output["outcome"]["exit_code"] == 4 and output["outcome"]["status"] == "error"
    assert "failed" in output["text"]


@pytest.mark.parametrize("kind", ["claude", "codex", "pi"])
def test_native_never_inherits_parent_session(ctx, kind):
    key = ShellHarness.from_spec(kind).session_meta_key
    ctx.parent_meta = {key: "parent-sid"}
    ctx.messages.extend(_mixed())
    ctx.meta["_spawnflow_restored"] = True
    _run(ctx, kind)
    argv = json.loads((ctx.workdir / "argv").read_text())
    assert "parent-sid" not in argv and "private" not in repr(argv)
    assert "found" in repr(argv)
