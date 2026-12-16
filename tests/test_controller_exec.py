"""Real CLI and shared Engine, without a provider or a developer's daemon."""

import os
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

import spawnflow.cli.main as cli
from spawnflow import AgentProfile, Flow, Graph, ShellHarness
from spawnflow.client.daemon import stop_daemon


def run(*args, cwd=None, check=True, **env):
    return subprocess.run(
        [sys.executable, "-m", "spawnflow.cli.main", *args],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=check,
        timeout=15,
    )


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith("SPAWNFLOW_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("SPAWNFLOW_DAEMON_HOME", str(tmp_path / "engine"))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    (project / "file").write_text("before")
    graph = tmp_path / "run"
    yield graph
    stop_daemon(graph)


def up(graph, monkeypatch, *args):
    result = run("up", str(graph), *args)
    for line in result.stdout.splitlines():
        export, pair = shlex.split(line)
        assert export == "export"
        monkeypatch.setenv(*pair.split("=", 1))
    assert os.environ["SPAWNFLOW_CONTROLLER"] not in (graph / ".daemon.json").read_text()
    return result.stderr


def post(action, **body):
    return httpx.post(
        f"{os.environ['SPAWNFLOW_URL']}/{action}",
        json=body,
        trust_env=False,
        headers={
            "X-RLM-Agent-Id": os.environ["SPAWNFLOW_AGENT_ID"],
            "X-Spawnflow-Controller": os.environ["SPAWNFLOW_CONTROLLER"],
        },
    )


def root(graph):
    return Graph.open(graph, readonly=True).agent(os.environ["SPAWNFLOW_AGENT_ID"])


def test_up_exec_down_historical_fork(checkout, monkeypatch):
    notice = up(checkout, monkeypatch)
    assert all(s in notice for s in (str(Path.cwd()), str(checkout), "untracked", "--no-snapshot"))
    initial = root(checkout)
    assert initial.read_file("file", at=initial.history[0].sha) == "before"
    Path("src").mkdir()
    result = run(
        "exec", "printf out; printf err >&2; echo cut > ../file; exit 7", cwd="src", check=False
    )
    assert (result.returncode, result.stdout, result.stderr) == (7, "out", "err")
    a = root(checkout)
    failed = a.head.sha
    assert a.messages()[-1].outcome == {"exit_code": 7, "cwd": "src", "status": "error"}
    assert a.messages()[-1].text == "outerr"
    run("exec", "--no-snapshot", "echo later > file")
    assert root(checkout).head.tree_sha is None
    run(
        "spawn",
        "--fork",
        "--at",
        failed[:12],
        "--name",
        "review",
        "--harness",
        "cmd:cat file",
        "review",
    )
    run("wait", "review", "--timeout", "8")
    child = Graph.open(checkout, readonly=True).agent("review")
    assert child.meta["at"] == failed
    assert child.workdir != Path.cwd() and (child.workdir / "file").read_text() == "cut\n"
    assert Path("file").read_text() == "later\n"
    assert root(checkout).steps == 2
    for options in (
        ["--at", "head"],
        ["--fork", "--at", "head", "--shared-workdir"],
        ["--fork", "--at", child.head.sha],
    ):
        assert run("spawn", *options, "bad fork", check=False).returncode
    assert post("spawn", task="bad", fork=True, at=failed, shared_workdir=True).status_code == 400
    assert run("down").stdout.strip() == "stopped"
    assert run("exec", "touch stale", check=False).returncode
    assert not Path("stale").exists()


def test_only_pinned_root_is_controller_and_hosts_never_dispatch(checkout, monkeypatch):
    g = Graph.open(checkout)
    other = g.spawn("worker", "unrelated")
    other.set_idle()
    host = g.spawn("native", "host owned", meta={"host_owned": True})
    up(checkout, monkeypatch, "--default-harness", "cmd:touch dispatched")
    a = root(checkout)
    secret = os.environ["SPAWNFLOW_CONTROLLER"]
    assert a.id != other.id and a.meta["host_owned"]
    for args in (
        {"SPAWNFLOW_CONTROLLER": ""},
        {"SPAWNFLOW_CONTROLLER": "invalid", "SPAWNFLOW_AUTO_CAPTURE": "1"},
        {"SPAWNFLOW_AGENT_ID": other.id},
        {"SPAWNFLOW_LEASE": "expired"},
        {"SPAWNFLOW_GRAPH": str(checkout.parent)},
        {"cwd": checkout.parent},
    ):
        assert run("exec", "touch forbidden", check=False, **args).returncode
    assert not Path("forbidden").exists() and not (checkout.parent / "forbidden").exists()
    run("send", a.id, "late mail")
    run("exec", "echo ok")
    run("down")
    assert not Path("dispatched").exists() and not (host.workdir / "dispatched").exists()
    assert root(checkout).steps == 1
    assert any(m.text.endswith("late mail") for m in root(checkout).messages())
    up(checkout, monkeypatch)
    assert root(checkout).id == a.id
    assert secret != os.environ["SPAWNFLOW_CONTROLLER"]
    assert run("exec", "touch forbidden", check=False, SPAWNFLOW_CONTROLLER=secret).returncode
    assert not Path("forbidden").exists()


def test_nested_exec_and_run_wide_opt_out(checkout, monkeypatch):
    assert "snapshotting" not in up(checkout, monkeypatch, "--no-snapshot")
    nested = shlex.join([sys.executable, "-m", "spawnflow.cli.main", "exec", "echo x >> calls"])
    run("exec", nested)
    assert Path("calls").read_text() == "x\n"
    assert root(checkout).steps == 1
    harness = """cmd:sh -c 'test -z "$SPAWNFLOW_CONTROLLER" && echo clean'"""
    run("spawn", "--name", "child", "--harness", harness, "child")
    run("wait", "child", "--timeout", "8")
    g = Graph.open(checkout, readonly=True)
    assert g.agent("child").steps == 1 and g.agent("child").last_message == "clean"
    assert not any(n.tree_sha for a in g.agents() for n in a.history)


def test_worker_exec_leaves_capture_to_active_owner(checkout):
    script = Path("worker.py")
    script.write_text(
        "import os, subprocess\n"
        "os.environ['SPAWNFLOW_AUTO_CAPTURE'] = '1'\n"
        "os.environ['SPAWNFLOW_CONTROLLER'] = 'must-not-be-forwarded'\n"
        """subprocess.run(['spawnflow', 'exec', 'test -z "$SPAWNFLOW_CONTROLLER" && echo x >> calls'], check=True)\n"""
        "print('captured by owner')\n"
    )
    g = Graph.open(checkout)
    agent = g.spawn("worker", "task", workdir=Path.cwd())
    harness = ShellHarness.from_spec(f"cmd:{sys.executable} {script}")
    Flow({"worker": AgentProfile(harness=harness)}).run(g)
    assert agent.last_message == "captured by owner"
    assert agent.steps == 1 and Path("calls").read_text() == "x\n"


def test_overlap_cancel_and_interrupted_exec(checkout, monkeypatch):
    up(checkout, monkeypatch)
    key = secrets.token_hex(16)
    assert post("exec/start", execution_id=key, command="first", cwd=str(Path.cwd())).is_success
    assert run("exec", "touch second", check=False).returncode
    assert not Path("second").exists()
    assert post("exec/cancel", execution_id=key, started=False).is_success
    run("exec", "echo ok")
    assert root(checkout).steps == 1
    key = secrets.token_hex(16)
    assert post("exec/start", execution_id=key, command="lost", cwd=str(Path.cwd())).is_success
    run("down")
    assert "interrupted exec" in root(checkout).head.meta["gaps"][0]
    assert not list((checkout / ".attempts").glob("*.pending"))


@pytest.mark.parametrize("lost", ["acknowledgement", "result"])
def test_retry_only_result_delivery(checkout, monkeypatch, lost):
    up(checkout, monkeypatch)
    original = cli._request
    deliveries = []

    def drop(method, path, body):
        if path != "/exec/complete":
            return original(method, path, body)
        deliveries.append(body)
        if lost == "result":
            raise ConnectionError("lost submission")
        response = original(method, path, body)
        if len(deliveries) == 1:
            raise ConnectionError("lost acknowledgement")
        return response

    monkeypatch.setattr(cli, "_request", drop)
    args = ["exec", "echo x >> calls"]
    if lost == "result":
        with pytest.raises(SystemExit, match="command ran but history is unconfirmed"):
            cli.main(args)
        assert root(checkout).head.meta["gaps"]
    else:
        cli.main(args)
        node = root(checkout).head
        assert node.tree_sha
        run("down")
        up(checkout, monkeypatch)
        assert post("exec/complete", **deliveries[0]).json()["sha"] == node.sha
        conflict = {**deliveries[0], "output": "different"}
        assert post("exec/complete", **conflict).status_code == 400
    assert len(deliveries) == 2 and deliveries[0] == deliveries[1]
    assert root(checkout).steps == 1 and Path("calls").read_text() == "x\n"
    assert not list((checkout / ".attempts").glob("*.pending"))


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_run_snapshot_policy(checkout, enabled):
    args = [] if enabled else ["--no-snapshot"]
    result = run("run", str(checkout), "--lead", "cmd:echo done", "--no-tree", *args, "task")
    lead = Graph.open(checkout).agent("lead")
    assert bool(lead.history[0].tree_sha) is enabled
    assert bool(lead.head.tree_sha) is enabled
    assert ("snapshotting" in result.stderr) is enabled


def test_flow_profile_snapshot_policy(checkout, capsys):
    g = Graph.open(checkout)
    active = g.spawn("default", "task", workdir=Path.cwd())
    disabled = g.spawn("off", "task", workdir=Path.cwd())
    harness = ShellHarness.from_spec("cmd:echo done")
    Flow(
        {
            "default": AgentProfile(harness=harness),
            "off": AgentProfile(harness=harness, snapshot_workdir=False),
        }
    ).run(g)
    assert "snapshot_workdir=False" in capsys.readouterr().err
    assert active.history[0].tree_sha is None
    assert active.read_file("file", at=active.head.sha) == "before"
    assert disabled.head.tree_sha is None
