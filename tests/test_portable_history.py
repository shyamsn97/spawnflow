"""Cross-harness contracts. Fake provider I/O, real Engine, Bash, graph, Git and CLI."""

import json

import pytest

from spawnflow import AgentProfile, ClaudeCodeHarness, CodexHarness, Flow, Graph, LLMResponse
from spawnflow.cli.main import main
from spawnflow.graph.types import _store_message


def _provider(tmp_path, kind, script):
    """Only replace the vendor executable. Use the real adapter and worker transport."""
    cli = tmp_path / kind
    cli.write_text("#!/usr/bin/env python3\nimport json, sys\n" + script)
    cli.chmod(0o755)
    harness = ClaudeCodeHarness if kind == "claude" else CodexHarness
    return AgentProfile(harness=harness(executable=str(cli)), guidance="none")


def _events(*events):
    return "".join(f"print({json.dumps(event)!r})\n" for event in events)


class _BashModel:
    def __init__(self, *commands):
        self.commands = iter(commands)
        self.inputs = []

    async def complete(self, model, system, messages, tools, *, store):
        assert [t["function"]["name"] for t in tools] == ["bash"]
        self.inputs.append(messages)
        return LLMResponse(
            text="", tool_call={"id": f"call_{len(self.inputs)}", "command": next(self.commands)}
        )


@pytest.mark.parametrize("kind", ["claude", "codex"])
def test_managed_failure_to_bash_after_source_shutdown(tmp_path, kind, capsys):
    """Reopen at an earlier tool result. Neither the CLI nor the parent session is needed."""
    command = "printf x >> attempts; printf broken > state; echo 'FAIL case-17'; exit 1"
    script = f"""
import subprocess
p = subprocess.run(['bash', '-c', {command!r}], capture_output=True, text=True)
assert p.returncode == 1
"""
    if kind == "claude":
        script += _events(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": command},
                        }
                    ]
                },
            }
        )
        script += """
result = dict(type="tool_result", tool_use_id="t1", content=p.stdout, is_error=True)
print(json.dumps(dict(type="user", message=dict(content=[result]))))
"""
        script += _events({"type": "result", "result": "later reply", "session_id": "old-sid"})
    else:
        script += _events({"type": "thread.started", "thread_id": "old-sid"})
        script += """
item = dict(type="command_execution", id="t1", command=p.args[-1],
            aggregated_output=p.stdout, exit_code=p.returncode)
print(json.dumps({"type": "item.completed", "item": item}))
"""
        script += _events(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "later reply"}},
            {"type": "turn.completed"},
        )
    graph = Graph.open(tmp_path / "run")
    source = graph.spawn("host", "Keep the public API.", name="alice")
    Flow({"host": _provider(tmp_path, kind, script)}).run(graph)
    (tmp_path / kind).unlink()
    assert source.last_message == "later reply"
    assert "old-sid" in source.meta.values()
    (cut,) = [n for n in source.nodes if source.messages(at=n.sha)[-1].role == "tool"]
    # A real graph child shares this directory. Forking Alice must not rewind either agent.
    reviewer = graph.spawn("host", "Review case-17.", parent=source, name="bob")
    assert reviewer.workdir == source.workdir
    (reviewer.workdir / "state").write_text("later edit")
    reviewer.record("printf 'later edit' > state", "")
    reviewer.set_done()
    source.inject("later instruction", from_agent_id=reviewer.id)
    source.set_done()
    original = {a.id: a.head for a in graph.agents()}
    graph.put("live", "newer than the cut")

    # Inspect the same cut through the offline CLI before forking through Python.
    saved = Graph.open(graph.dir, readonly=True)
    events = saved.events()
    main(["graph", str(graph.dir), "messages", "alice", "--at", cut.sha, "--json"])
    task, call, result = json.loads(capsys.readouterr().out)
    assert [task["sha"], call["sha"], result["sha"]] == list(cut.message_shas)
    (tool,) = call["tool_calls"]
    assert tool.get("name", "bash") == "bash"
    assert tool.get("input", tool)["command"] == command
    assert result["call_id"] == tool["id"]
    assert "FAIL case-17" in result["text"]

    reopened = Graph.open(graph.dir)
    assert reopened.events() == events
    branch = reopened.agent("alice").fork(at=cut.sha, profile="internal", task="Repair case-17.")
    assert branch.head.parent == cut.sha
    assert branch.head.message_shas[:-1] == cut.message_shas
    assert branch.workdir != source.workdir
    assert (branch.workdir / "state").read_text() == "broken"
    assert reopened.get("live") == "newer than the cut"
    model = _BashModel("cat state; printf fixed > state", "spawnflow done")
    Flow({"internal": AgentProfile(client=model)}).run(reopened)
    first, second = model.inputs
    assert first[0].text == "Keep the public API."
    assert sum("FAIL case-17" in m.text for m in first) == 1
    assert any(m.text == "Repair case-17." for m in first)
    assert "later instruction" not in repr(first) and "later reply" not in repr(first)
    assert "old-sid" not in repr(first)
    assert any(m.role == "tool" and m.text.strip() == "broken" for m in second)
    assert branch.state == "DONE"
    assert branch.read_file("state") == "fixed"
    assert (branch.workdir / "attempts").read_text() == "x"
    assert (source.workdir / "attempts").read_text() == "x"
    assert (source.workdir / "state").read_text() == "later edit"
    final = Graph.open(graph.dir)
    assert {aid: final.agent(aid).head for aid in original} == original
    assert final.agent("bob").parent_id == source.id
    assert final.agent("bob").read_file("state") == "later edit"


@pytest.mark.parametrize("kind", ["claude", "codex"])
def test_bash_to_fresh_managed_session_via_cli_fork(tmp_path, kind, capsys):
    graph = Graph.open(tmp_path / "run")
    source = graph.spawn("internal", "Diagnose the failure.", name="alice")
    model = _BashModel("printf first > state; echo evidence-42", "spawnflow done")
    Flow({"internal": AgentProfile(client=model)}).run(graph)
    cut = next(n for n in source.nodes if n.op == "step")
    source.tag(claude_session_id="wrong-session", codex_thread_id="wrong-session")
    (source.workdir / "state").write_text("future")
    main(
        [
            "graph",
            str(graph.dir),
            "fork-agent",
            "alice",
            "--at",
            cut.sha,
            "--profile",
            "host",
            "--task",
            "Check the fix.",
            "--json",
        ]
    )
    child_id = json.loads(capsys.readouterr().out)["id"]
    script = """
from pathlib import Path
Path("argv.json").write_text(json.dumps(sys.argv[1:]))
"""
    if kind == "claude":
        script += _events({"type": "result", "result": "ok", "session_id": "new-session"})
    else:
        script += _events(
            {"type": "thread.started", "thread_id": "new-session"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
        )
    reopened = Graph.open(graph.dir)
    Flow({"host": _provider(tmp_path, kind, script)}).run(reopened)
    child = reopened.agent(child_id)
    args = json.loads(child.read_file("argv.json"))
    assert not {"--resume", "--fork-session", "resume", "fork", "wrong-session"}.intersection(args)
    prompt = args[args.index("-p") + 1] if kind == "claude" else args[-1]
    assert "Diagnose the failure." in prompt and "evidence-42" in prompt
    assert "Check the fix." in prompt and "spawnflow done" not in prompt
    assert child.read_file("state") == "first"
    assert "new-session" in child.meta.values()
    assert not (source.workdir / "argv.json").exists()


def test_structured_batch_survives_team_restore_without_original_graph(tmp_path, capsys):
    """Start below the adapters: can the existing graph itself retain native evidence?"""
    graph = Graph.open(tmp_path / "run")
    alice = graph.spawn("host", "Investigate", name="alice")
    bob = graph.spawn("host", "Inspect files", name="bob", parent=alice)
    calls = [
        {"id": "r1", "name": "Read", "input": {"file_path": "notes"}},
        {"id": "g1", "name": "Glob", "input": {"pattern": "tests/**"}},
    ]
    (bob.workdir / "notes").write_text("original")
    # Simulate a completed batch with results delivered in reverse order.
    batch = [
        _store_message(graph.store, "assistant", "Checking", tool_calls=calls),
        _store_message(graph.store, "tool", "tests/test_case.py", call_id="g1"),
        _store_message(graph.store, "tool", "original", call_id="r1"),
    ]
    cut = bob.commit_step(
        batch, base_msg_count=1, tree_sha=graph.store.snapshot_dir(bob.workdir), wants_done=True
    )
    alice.inject("Found the test", from_agent_id=bob.id)
    alice.set_done()
    saved = graph.checkpoint()
    (alice.workdir / "notes").write_text("future")
    team = graph.fork(at=saved, into=tmp_path / "team")
    graph.dir.rename(tmp_path / "disconnected")

    reopened = Graph.open(team.dir)
    reviewer = reopened.agent("bob")
    assert reviewer.parent_id == reopened.agent("alice").id
    assert reviewer.workdir == reopened.agent("alice").workdir
    assert reopened.agent("alice").messages()[-1].text == "Found the test"
    main(["graph", str(team.dir), "messages", "bob", "--at", cut.sha, "--json"])
    _, assistant, *results = json.loads(capsys.readouterr().out)
    assert assistant["tool_calls"] == calls
    assert [(m["call_id"], m["text"]) for m in results] == [
        ("g1", "tests/test_case.py"),
        ("r1", "original"),
    ]
    branch = reviewer.fork(at=cut.sha, profile="internal", task="Continue")
    assert branch.head.message_shas[1:-1] == tuple(batch)
    assert (branch.workdir / "notes").read_text() == "original"
    assert branch.workdir != reviewer.workdir


@pytest.fixture
def native_read(tmp_path):
    graph = Graph.open(tmp_path / "run")
    source = graph.spawn("host", "Inspect a file.")
    read = {"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "notes"}}
    result = {"type": "tool_result", "tool_use_id": "r1", "content": "observed-23"}
    script = _events(
        {"type": "assistant", "message": {"content": [read]}},
        {"type": "user", "message": {"content": [result]}},
        {"type": "result", "result": "finished", "session_id": "old"},
    )
    Flow({"host": _provider(tmp_path, "claude", script)}).run(graph)
    (tmp_path / "claude").unlink()
    saved = Graph.open(graph.dir).agent(source.id)
    assert saved.last_message == "finished"
    assert [m.text for m in saved.messages() if m.role == "tool"] == ["observed-23"]
    return saved


def test_native_call_round_trips_through_storage(native_read):
    messages = native_read.messages()
    (call,) = [tc for m in messages for tc in m.all_tool_calls]
    (result,) = [m for m in messages if m.role == "tool"]
    assert call.get("name") == "Read"
    assert call.get("input") == {"file_path": "notes"}
    assert call["id"] == result.call_id == "r1"


def test_native_read_is_evidence_not_a_bash_call(native_read):
    native_read.fork(at=native_read.head.sha, profile="internal", task="Continue.")
    model = _BashModel("spawnflow done")
    Flow({"internal": AgentProfile(client=model)}).run(native_read.graph)
    (messages,) = model.inputs
    evidence = "\n".join(m.text for m in messages)
    assert not any(m.all_tool_calls for m in messages)
    assert not any(m.role == "tool" for m in messages)
    assert "Read" in evidence and "notes" in evidence and "observed-23" in evidence


def test_skipped_capture_cannot_claim_previous_files(tmp_path):
    agent = Graph.open(tmp_path / "run").spawn("internal", "edit")
    (agent.workdir / "state").write_text("before")
    before = agent.record("write before", "ok")
    (agent.workdir / "state").write_text("after")
    after = agent.record("write after", "ok", snapshot_workdir=False)
    assert after.tree_sha is None
    with pytest.raises(ValueError, match="No workspace snapshot"):
        agent.fork(at=after.sha)
    assert agent.read_file("state", at=before.sha) == "before"
