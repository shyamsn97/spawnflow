import json
import subprocess
import sys
from pathlib import Path

import pytest

from spawnflow.graph import Graph, NodeState, Usage, _store_message


def test_live_handles_round_trip_and_detach(tmp_path: Path) -> None:
    g = Graph.open(tmp_path)
    a = g.spawn("worker", "first", name="a")
    owner = Graph.open(tmp_path)

    def call(op, body):
        result = owner.dispatch(op, json.loads(json.dumps(body)))
        return json.loads(json.dumps(result))

    owner.acquire_writer()
    try:
        g.bind(call)
        owner.agent(a.id).inject("next")
        assert a.messages()[-1].text == "next"
        node = a.record("pwd", "here")
        a.tag(agent_id="tag", role="lead")
        a.watch("jobs/", match="run")
        child = g.spawn("worker", "child", parent=a, key="one", meta={"trial": 2})
        assert child.graph is g and child.meta == {"trial": 2, "spawn_key": "one"}
        assert g.spawn("worker", "again", parent=a.id, key="one").id == child.id
        branch = a.fork(at=node.sha, workdir=tmp_path / "branch", inherit_watches=True)
        assert branch.head.parent == node.sha and branch.watches == a.watches
        assert [c.id for c in a.children()] == [child.id, branch.id]
        assert g.agent("a").meta["agent_id"] == "tag"
        assert [c.id for c in g.top_level_agents()] == [a.id]
        assert {c.id for c in g.watchers_for("jobs/1", "run")} == {a.id, branch.id}
        assert g.put("jobs/1", "run", if_absent=True) == ("jobs/1", True)
        assert g.put("jobs/1", "other", if_absent=True) == ("jobs/1", False)
        assert g.get("jobs/1") == "run" and g.unread_count(a.id, "jobs") == 1
        source = "print('π')\r\n"
        g.put("solutions/1", source)
        assert owner.get("solutions/1") == g.get("solutions/1") == source
        with pytest.raises(PermissionError):
            g.store.put_bytes(b"bypass")
        assert g.list("jobs", reader=a.id)[0]["new"]
        assert owner.unread_count(a.id, "jobs") == 0
        g.add_usage(Usage(input_tokens=42))
        assert g.usage().input_tokens == 42 and g.usage([a]) == Usage()
        a.set_idle()
        assert [c.id for c in g.agents(state=NodeState.IDLE)] == [a.id]
        assert g.events() == owner.events() and g.format_tree() == owner.format_tree()
        with pytest.raises(PermissionError):
            g.store.put_kv("bypass", "bad")
    finally:
        owner.release_writer()
        g.unbind()
    assert a.state == NodeState.IDLE and g.usage().input_tokens == 42
    assert branch.id == g.agent(branch.name).id
    a.inject("offline")
    assert Graph.open(tmp_path, readonly=True).agent(a.id).messages()[-1].text == "offline"


def test_stale_writer_and_symlink(tmp_path: Path) -> None:
    g = Graph.open(tmp_path / "run")
    a = g.spawn("worker", "task")
    alias = tmp_path / "alias"
    alias.symlink_to(g.dir, target_is_directory=True)
    owner = Graph.open(alias)
    a.tag(last_offline=True)
    owner.acquire_writer()
    try:
        assert owner.agent(a.id).meta["last_offline"]
        owner.agent(a.id).inject("live")
        with pytest.raises(RuntimeError, match="writer"):
            g.acquire_writer()
        with pytest.raises(RuntimeError, match="writer"):
            g.store.write_agent(a.id, {})
        g.bind(owner.dispatch)
        g.unbind()
        with pytest.raises(RuntimeError, match="writer"):
            a.fork(workdir=tmp_path / "blocked")
        assert not (tmp_path / "blocked").exists()
        # Import the graph package alone, without the SDK or any third-party modules.
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import graph, sys; graph.Graph.open(sys.argv[1]).put('bad', 'write')",
                str(g.dir),
            ],
            cwd=Path(__file__).resolve().parents[1] / "spawnflow",
            capture_output=True,
            text=True,
        )
        assert result.returncode and "locked by another writer" in result.stderr
    finally:
        owner.release_writer()
    a.inject("offline")
    owner.agent(a.id).tag(other=True)  # No event; sequence alone cannot fence stale edits.
    a.tag(final=True)
    assert a.meta == {"last_offline": True, "other": True, "final": True}
    assert [m.text for m in a.messages()] == ["task", "live", "offline"]
    assert [e.seq for e in g.events()] == [1, 2, 3]


def test_disconnect_and_allowlist(tmp_path: Path) -> None:
    g = Graph.open(tmp_path)
    a = g.spawn("worker", "task")
    sha = a.head.sha
    for op in ("_emit", "release_writer", "__init__", "store", "_commit", "put_bytes"):
        with pytest.raises(ValueError):
            g.dispatch(op, {})

    def lost(op, body):
        raise ConnectionError(op)

    g.bind(lost)
    with pytest.raises(ConnectionError):
        a.inject("lost")
    with pytest.raises(ConnectionError):
        _ = a.state
    assert a.messages(at=sha)[0].text == "task"
    g.unbind()
    assert a.head.sha == sha


def test_attempt_id_persists_with_mail(tmp_path: Path) -> None:
    g = Graph.open(tmp_path)
    a = g.spawn("worker", "first")
    msg = _store_message(g.store, "assistant", "finished")
    a.inject("mail")
    a.commit_step([msg], base_msg_count=1, wants_idle=True, attempt_id="turn-1")
    reopened = Graph.open(tmp_path, readonly=True).agent(a.id)
    assert reopened.head.meta == {"attempt_id": "turn-1"}
    assert reopened.state == NodeState.RUNNING and reopened.messages()[-1].text == "mail"
