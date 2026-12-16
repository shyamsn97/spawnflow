"""Offline team forks, strict agent history, and the standalone graph CLI."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from spawnflow import AgentProfile, Flow, Graph, NodeState, ObjectStore, ShellHarness, Usage
from spawnflow.cli.main import main
from spawnflow.harness.bash import ensure_cli_shim


def test_restore_team_at_checkpoint_not_last_agent_head(tmp_path):
    g = Graph.open(tmp_path / "source")
    a = g.spawn("worker", "write", name="alice")
    (a.workdir / "app").write_text("original")
    a1 = a.record("write app", "ok")
    a.watch("tests/", match="yes")
    a.tag(label="initial", session_id="original", codex_thread_id="parent")
    b = g.spawn("worker", "test", parent=a, key="test", name="bob")
    (b.workdir / "test").write_text("first")
    b.record("add test", "ok")
    b.set_done()
    g.put("tests/ready", "yes", author=b.id)
    g.add_usage(Usage(input_tokens=15, cost_usd=1.0))
    saved_events, saved_kv, saved_usage = g.events(), g.get_entry("tests/ready"), g.usage()
    assert g.workspaces() == {a.workdir.resolve(): [a.id, b.id]}
    assert a.head.tree_sha != b.head.tree_sha
    cp = g.checkpoint()
    saved = g.get_checkpoint(cp)
    assert saved["event_seq"] == len(saved_events)
    assert saved["workspaces"] == [{"agents": [a.id, b.id], "tree_sha": b.head.tree_sha}]
    assert g.events() == saved_events and a.head == a1
    (b.workdir / "test").write_text("later")
    a.record("update test", "ok")
    a.tag(label="later")
    a.unwatch("tests/")
    g.spawn("worker", "new agent")
    g.put("tests/ready", "later")
    g.add_usage(Usage(input_tokens=50))
    new_head = a.head

    alt = Graph.open(g.dir).fork(at=cp[:10], into=tmp_path / "alt")
    other = g.fork(at=cp, into=tmp_path / "other")
    alice, bob = alt.agent("alice"), alt.agent("bob")
    assert alice.workdir == bob.workdir != a.workdir
    assert alt.workspaces() == {alice.workdir: [a.id, b.id]}
    assert alice.workdir.is_relative_to(alt.dir)
    assert (alice.workdir / "test").read_text() == alice.read_file("test") == "first"
    assert alice.head.op == "restore" and alice.head.parent == a1.sha
    assert alice.head.message_shas == a1.message_shas and alice.steps == 1
    assert alice.meta == {"label": "initial"}
    assert bob.state == NodeState.DONE and bob.head == b.head
    assert alt.events()[:-1] == saved_events
    assert alt.events()[-1].kind == "restore" and alt.events()[-1].seq == len(saved_events) + 1
    assert len(alt.agents()) == 2 and alt.usage() == saved_usage
    assert alt.spawn("worker", "again", parent=alice, key="test").id == bob.id
    assert alt.watchers_for("tests/ready", "yes")[0].id == alice.id
    assert alt.get_entry("tests/ready") == saved_kv
    assert alt.put("tests/ready", "no", if_absent=True)[1] is False
    assert json.loads((alt.dir / "lineage.json").read_bytes())["sha"] == cp
    (alice.workdir / "test").write_text("alt")
    alt.put("tests/ready", "no")
    assert other.get("tests/ready") == "yes"
    assert (other.agent(b.id).workdir / "test").read_text() == "first"
    assert g.get("tests/ready") == (a.workdir / "test").read_text() == "later"
    assert a.head == new_head
    with pytest.raises(KeyError):
        alt.store.get_obj(new_head.sha)

    g.dir.rename(tmp_path / "removed")
    reopened = Graph.open(alt.dir)
    assert reopened.agent(a.id).read_file("app", at=a1.sha) == "original"
    nested = reopened.fork(at=reopened.checkpoint(), into=tmp_path / "nested")
    assert nested.agent(b.id).read_file("test") == "alt"
    assert nested.agent(b.id).state == NodeState.DONE


def test_workspace_identity_external_consent_and_overlap(tmp_path):
    g = Graph.open(tmp_path / "graph")
    repo = tmp_path / "repo"
    one = g.spawn("w", "a", workdir=repo, snapshot_workdir=True)
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    two = g.spawn("w", "b", workdir=alias)
    three = g.spawn("w", "c")
    assert g.workspaces() == {repo.resolve(): [one.id, two.id], three.workdir: [three.id]}
    with pytest.raises(ValueError, match="include_external"):
        g.checkpoint()
    cp = g.checkpoint(include_external=[alias])
    assert len({w["tree_sha"] for w in g.get_checkpoint(cp)["workspaces"]}) == 1
    with pytest.raises(ValueError, match="overlaps"):
        g.fork(at=cp, into=repo / "other")
    alt = g.fork(at=cp, into=tmp_path / "restored")
    shared = alt.agent(one.id)
    assert shared.workdir == alt.agent(two.id).workdir != alt.agent(three.id).workdir
    assert shared.workdir.is_relative_to(alt.dir) and shared.workdir.is_dir()
    assert alt.spawn("w", "child", parent=shared).workdir == shared.workdir
    g.spawn("w", "nested", workdir=repo / "sub")
    with pytest.raises(ValueError, match="Overlapping workspaces"):
        g.checkpoint(include_external=[repo, repo / "sub"])


def test_strict_history_never_borrows_or_overwrites_current_files(tmp_path):
    g = Graph.open(tmp_path / "graph")
    a = g.spawn("w", "a")
    early = a.head.sha
    b = g.spawn("w", "b", parent=a)
    (b.workdir / "new").write_text("from B")
    with pytest.raises(FileNotFoundError):
        a.read_file("new", at=early)
    assert a.read_file("new") == "from B"
    assert not (a.fork(at=early).workdir / "new").exists()
    with pytest.raises(ValueError):
        a.fork(at=early, shared_workdir=True)
    with pytest.raises(ValueError):
        a.fork(at=early, workdir=b.workdir)
    external = g.spawn("w", "ext", workdir=tmp_path / "external")
    (external.workdir / "new").write_text("today")
    with pytest.raises(ValueError, match="No workspace snapshot"):
        external.fork(at=external.head.sha)
    assert (external.fork().workdir / "new").read_text() == "today"
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep").write_text("user data")
    with pytest.raises(FileExistsError):
        a.fork(at=early, workdir=occupied)
    assert (occupied / "keep").read_text() == "user data"


def test_writer_fencing_and_failures_do_not_publish(tmp_path, monkeypatch):
    g = Graph.open(tmp_path / "source")
    a = g.spawn("w", "a")
    owner = Graph.open(g.dir)
    owner.acquire_writer()
    try:
        with pytest.raises(RuntimeError, match="writer"):
            g.checkpoint()
        with pytest.raises(RuntimeError, match="offline"):
            owner.checkpoint()
        g.bind(owner.dispatch)
        with pytest.raises(RuntimeError, match="offline"):
            g.checkpoint()
        g.unbind()
    finally:
        owner.release_writer()
    pending = g.dir / ".attempts" / "failed.pending"
    pending.parent.mkdir()
    pending.write_text(a.id)
    with pytest.raises(RuntimeError, match="pending"):
        g.checkpoint()
    pending.unlink()

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(ObjectStore, "retain_history", fail)
        with pytest.raises(OSError, match="simulated"):
            g.checkpoint()
    assert g.checkpoints() == []
    cp = g.checkpoint()
    with monkeypatch.context() as patch:
        patch.setattr(ObjectStore, "restore_tree", fail)
        with pytest.raises(OSError, match="simulated"):
            g.fork(at=cp, into=tmp_path / "dest")
    assert not (tmp_path / "dest").exists()
    assert not list(tmp_path.glob(".spawnflow-fork-*"))
    owner.agent(a.id).tag(later=True)
    assert g.fork(at=cp, into=tmp_path / "dest").agent(a.id).meta == {}
    with pytest.raises(FileExistsError):
        g.fork(at=cp, into=tmp_path / "dest")
    with pytest.raises(KeyError):
        g.fork(at=a.head.sha, into=tmp_path / "invalid")


def test_concurrent_publication_has_one_winner(tmp_path):
    dest = tmp_path / "dest"

    def attempt(name):
        graph = Graph.open(tmp_path / name)
        graph.spawn("w", name, name=name)
        try:
            graph.fork(at=graph.checkpoint(), into=dest)
        except FileExistsError:
            return None
        return name

    with ThreadPoolExecutor(2) as pool:
        winners = list(filter(None, pool.map(attempt, ["a", "b"])))
    assert winners == [Graph.open(dest).agents()[0].name]


def test_historical_git_retention_and_legacy_trees(tmp_path):
    g = Graph.open(tmp_path / "source")
    agent = g.spawn("worker", "task")
    legacy = g.store.put_obj("tree", {"files": {"legacy": g.store.put_bytes(b"legacy")}})
    node = agent.commit_step([], base_msg_count=1, tree_sha=legacy)
    (agent.workdir / "file").write_text("early")
    before = agent.record("cmd", "ok")
    (agent.workdir / "file").write_text("late")
    agent.record("cmd", "ok")
    cp = g.checkpoint()
    for graph in (g, g.fork(at=cp, into=tmp_path / "fork")):
        # The shadow index is not a retention mechanism. Both trees must be reachable by ref.
        reachable = subprocess.check_output(
            ["git", "--git-dir", graph.store.git_dir, "rev-list", "--objects", "--all"]
        )
        assert before.tree_sha.encode() in reachable
        assert graph.agent(agent.id).read_file("file", at=before.sha) == "early"
        assert graph.agent(agent.id).read_file("legacy", at=node.sha) == "legacy"


def test_capture_and_checkout_once_per_workspace(tmp_path, monkeypatch):
    g = Graph.open(tmp_path / "source")
    parent = g.spawn("w", "lead")
    for _ in range(25):
        g.spawn("w", "shared", parent=parent)
    g.spawn("w", "separate")
    for _ in range(1000):
        parent.set_idle()
    calls = []
    for name in ("snapshot_dir", "restore_tree"):

        def count(self, *args, fn=getattr(ObjectStore, name)):
            calls.append(fn.__name__)
            return fn(self, *args)

        monkeypatch.setattr(ObjectStore, name, count)
    cp = g.checkpoint()
    fork = g.fork(at=cp, into=tmp_path / "branch")
    assert calls == ["snapshot_dir"] * 2 + ["restore_tree"] * 2
    assert fork.agent(parent.id).head == parent.head


def test_standalone_checkpoint_commands(tmp_path):
    g = Graph.open(tmp_path / "source")
    a = g.spawn("w", "lead", name="alice")
    a.inject("next")
    shim = ensure_cli_shim(tmp_path / "bin") / "spawnflow"

    def cli(*args):
        result = subprocess.run(
            [sys.executable, "-IS", str(shim), "graph", str(g.dir), *args, "--json"],
            capture_output=True,
            text=True,
            check=True,
            cwd=tmp_path,
        )
        return json.loads(result.stdout)

    cp = cli("checkpoint")
    assert cli("checkpoints")[0]["sha"] == cp["sha"]
    assert cli("checkpoint", "show", cp["sha"][:8]) == g.get_checkpoint(cp["sha"])
    assert cli("workspaces") == {str(a.workdir): [a.id]}
    dest = tmp_path / "dest"
    assert cli("fork", "--at", cp["sha"][:8], "--into", dest)["dir"] == str(dest.resolve())
    child = cli("fork-agent", "alice", "--at", "head~1", "--name", "earlier")
    assert Graph.open(g.dir).agent(child["id"]).head.parent == a.head.parent
    assert len(Graph.open(dest).agents()) == 1


def test_cli_external_consent_and_errors(tmp_path, capsys):
    g = Graph.open(tmp_path / "run")
    agent = g.spawn("w", "task", workdir=tmp_path / "repo")
    args = ["graph", str(g.dir)]
    with pytest.raises(SystemExit):
        main([*args, "checkpoint"])
    assert "include_external" in capsys.readouterr().err
    main([*args, "checkpoint", "--include-external", str(agent.workdir)])
    sha = capsys.readouterr().out.strip()
    assert g.checkpoints()[0]["sha"] == sha
    with pytest.raises(SystemExit):
        main([*args, "files", agent.id, "--at", "head"])
    assert "no workspace snapshot" in capsys.readouterr().err


def test_shell_branch_uses_recorded_messages_not_source_session(tmp_path):
    graph = Graph.open(tmp_path / "source")
    parent = graph.spawn("worker", "original task")
    parent.record("show", "original result")
    parent.tag(session_id="bad-parent")
    child = parent.fork(task="second task")
    child.tag(session_id="bad-child")
    parent.set_done()
    cp = graph.checkpoint()
    alt = graph.fork(at=cp, into=tmp_path / "fork")
    h = ShellHarness(
        start=[sys.executable, "-c", "import sys; print(sys.argv[1])", "{prompt}"],
        resume=["unexpected-resume"],
        fork=["unexpected-fork"],
    )
    Flow({"worker": AgentProfile(harness=h, guidance="none")}).run(alt)
    text = alt.agent(child.id).last_message
    assert "original task" in text and "original result" in text and "second task" in text
