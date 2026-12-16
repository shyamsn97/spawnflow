"""Completed observations are portable, idempotent steps, never instructions to run."""

import io
import json
import sys

import pytest

from spawnflow.cli.graph import main
from spawnflow.graph import Graph, Message, Node, NodeState, Usage, _store_message


def test_append_batch_keeps_native_evidence_and_state(tmp_path):
    graph = Graph.open(tmp_path)
    a = graph.spawn("worker", "inspect")
    a.set_idle()
    calls = [
        {
            "id": "read",
            "name": "Read",
            "input": {"path": "π" * 5000, "limits": [1, 2]},
            "output": "file contents",
            "outcome": {"truncated": True, "result": {"lines": [1, 2]}},
        },
        {
            "id": "test",
            "name": "bash",
            "input": {"command": "pytest", "timeout": 10},
            "output": "FAIL\n",
            "outcome": {"exit_code": 1, "status": "error"},
        },
    ]
    node = a.append(calls=calls, assistant="Checking.")
    saved = Graph.open(tmp_path).agent(a.id)
    assert saved.head == node and saved.state == NodeState.IDLE and saved.steps == 1
    assert [e.sha for e in saved.graph.events() if e.kind == "step"] == [node.sha]
    _, assistant, *results = saved.messages()
    assert assistant.text == "Checking."
    assert assistant.tool_calls[1]["command"] == "pytest"
    assert assistant.tool_calls[1]["timeout"] == 10
    for raw, tc, result in zip(calls, assistant.tool_calls, results, strict=True):
        assert {k: tc[k] for k in ("name", "id", "input")} == {
            k: raw[k] for k in ("name", "id", "input")
        }
        assert result.call_id == raw["id"] and result.text == raw["output"]
        assert result.outcome == raw["outcome"]
        assert Message.from_obj(result.sha, result.as_obj()) == result
    saved.set_done()
    with pytest.raises(ValueError, match="DONE"):
        saved.record("new", "result")


def test_legacy_bash_read_does_not_rewrite_objects(tmp_path):
    g = Graph.open(tmp_path)
    legacy = {"id": "old", "command": "Read(file)", "timeout": 20}
    sha = g.store.put_obj("message", {"role": "assistant", "tool_call": legacy})
    msg = Message.from_obj(sha, g.store.get_obj(sha))
    assert msg.all_tool_calls == (
        {**legacy, "name": "bash", "input": {"command": "Read(file)", "timeout": 20}},
    )
    assert g.store.get_obj(sha)["tool_call"] == legacy
    stored = _store_message(g.store, "assistant", "", tool_calls=[legacy])
    assert g.store.get_obj(stored)["tool_calls"] == list(msg.all_tool_calls)


def test_bound_retries_survive_reopen_and_scope_keys_to_actor(tmp_path):
    client = Graph.open(tmp_path)
    a = client.spawn("worker", "task")
    owner = Graph.open(tmp_path)
    owner.acquire_writer()
    try:
        client.bind(lambda op, body: owner.dispatch(op, json.loads(json.dumps(body))))
        args = dict(command="false", output="failed", exit_code=1, cwd="src", source_id="k")
        original = a.append(**args)
        assert isinstance(original, Node)
        assert a.messages()[-1].outcome == {"exit_code": 1, "cwd": "src"}
        assert a.record(**args) == original
        assert a.commit_step([], base_msg_count=3).tree_sha == original.tree_sha
        assert a.commit_step([], base_msg_count=3, tree_sha=None).tree_sha is None
        assert owner.dispatch("record", {"agent_id": a.id, **args}) == original.sha
    finally:
        owner.release_writer()
        client.unbind()

    a = Graph.open(tmp_path).agent(a.id)
    child = a.fork(at=original.sha)
    assert child.append(**args).agent_id == child.id
    a.set_done()
    done, events = a.head, a.graph.events()
    saved = Graph.open(tmp_path).agent(a.id)
    assert saved.append(**args) == original
    with pytest.raises(ValueError, match="conflict"):
        saved.append(**{**args, "output": "changed"})
    assert saved.head == done and saved.graph.events() == events


@pytest.mark.parametrize("worker", [False, True])
def test_forks_require_a_complete_prefix_and_fresh_session(tmp_path, worker):
    g = Graph.open(tmp_path)
    a = g.spawn("worker", "task", meta={"session_id": "old", "capture_scope": "explicit"})
    assert a.head.meta == {"capture_scope": "explicit"}
    good = a.append("false", exit_code=1)
    current = a.fork()
    assert current._data()["restored"] and "session_id" not in current.meta
    with pytest.raises(ValueError, match="history"):
        a.fork(at=current.head.sha)
    gaps = ["missing result for read"]
    if worker:
        msg = _store_message(g.store, "assistant", "Incomplete.")
        a.inject("mail")
        bad = a.commit_step(
            [msg], base_msg_count=3, gaps=gaps, usage=Usage(input_tokens=7), attempt_id="t"
        )
        assert a.usage.input_tokens == 7 and a.messages()[-1].text == "mail"
        assert bad.meta["attempt_id"] == "t"
    else:
        bad = a.append("other", "output", gaps=gaps)
    assert bad.meta["gaps"] == gaps and not bad.meta["complete"]
    assert bad.meta["capture_scope"] == "explicit"
    later = a.append("true", exit_code=0)
    a.tag(session_id="new", latest="not in prefix")
    a.inject("later")
    saved = Graph.open(tmp_path).agent(a.id)
    for at in (bad.sha, later.sha, saved.head.sha, None):
        with pytest.raises(ValueError, match="gap.*missing result"):
            saved.fork(at=at)
    early = saved.fork(at=good.sha)
    assert early.head.message_shas == good.message_shas and early._data()["restored"]
    assert early.meta == {"at": good.sha, "forked_from": a.id}


def test_reject_invalid_or_incomplete_batch_before_commit(tmp_path):
    a = Graph.open(tmp_path).spawn("worker", "task")
    call = {"id": "x", "name": "Read", "input": {}, "output": ""}
    for kwargs in (
        {},
        {"tool": "Read"},
        {"input": {}, "command": "echo"},
        {"tool": "Read", "input": {"file": object()}},
        {"calls": []},
        {"calls": [call, call]},
        {"calls": [call], "output": "extra"},
        {"calls": [{"id": "x", "name": "Read", "input": {}}]},
        {"command": "true", "gaps": "missing"},
    ):
        with pytest.raises(ValueError):
            a.append(**kwargs)
    assert a.steps == 0 and len(a.graph.events()) == 1


def test_cli_append_and_inspection(tmp_path, capsys, monkeypatch):
    a = Graph.open(tmp_path).spawn("worker", "task", name="alice")
    root = str(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO("line one\nline two\n"))
    main(
        [
            root,
            "append",
            "alice",
            "--tool",
            "Read",
            "--input",
            '{"path":"α.py"}',
            "--call-id",
            "r1",
            "--outcome",
            '{"truncated":true}',
            "--json",
        ]
    )
    sha = json.loads(capsys.readouterr().out)["sha"]
    main([root, "messages", "alice", "--at", sha, "--json"])
    _, call, result = json.loads(capsys.readouterr().out)
    assert call["tool_calls"] == [{"id": "r1", "name": "Read", "input": {"path": "α.py"}}]
    assert result["text"] == "line one\nline two\n" and result["outcome"] == {"truncated": True}
    for opts in ([], ["--full"]):
        main([root, "messages", "alice", *opts])
        text = capsys.readouterr().out
        assert all(s in text for s in ("Read", "r1", "α.py", "truncated")) and "[bash" not in text
    for key in ("Read", "α.py", "r1", "truncated"):
        with pytest.raises(SystemExit) as exc:
            main([root, "grep", "-F", key, "--in", "messages"])
        assert exc.value.code == 0 and key in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", io.StringIO("oops"))
    cmd = f"touch {a.workdir / 'never'}"
    main(
        [
            root,
            "append",
            "alice",
            "--command",
            cmd,
            "--exit-code",
            "1",
            "--no-snapshot",
            "--gap",
            "lost event",
        ]
    )
    saved = Graph.open(root).agent("alice")
    assert saved.head.sha == capsys.readouterr().out.strip() and saved.head.tree_sha is None
    assert not (a.workdir / "never").exists()
    assert saved.messages()[-1].outcome["exit_code"] == 1
    main([root, "history", "alice", "--json", "--last", "1"])
    (last,) = json.loads(capsys.readouterr().out)
    assert last["meta"]["gaps"] == ["lost event"] and last["tree_sha"] is None
