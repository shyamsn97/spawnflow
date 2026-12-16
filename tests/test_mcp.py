"""Exercise the Claude plugin's stdio protocol and the real Engine without model calls."""

import asyncio
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from spawnflow import AgentProfile, Flow, Graph, MaxDepth, TurnResult
from spawnflow.cli import mcp
from spawnflow.client.daemon import start_daemon, stop_daemon

ROOT = Path(__file__).parents[1]
MCP = [sys.executable, "-m", "spawnflow.cli.main", "mcp"]


def call(tool, **arguments):
    return {"method": "tools/call", "params": {"name": f"spawnflow_{tool}", "arguments": arguments}}


def exchange(env, *requests):
    lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            }
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        *(json.dumps({"jsonrpc": "2.0", "id": i, **r}) for i, r in enumerate(requests, 1)),
    ]
    proc = subprocess.run(
        MCP,
        input="\n".join(lines) + "\n",
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(range(len(requests) + 1))
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[0]["result"]["capabilities"] == {"tools": {}}
    for key in ("SPAWNFLOW_CONTROLLER", "SPAWNFLOW_URL", "SPAWNFLOW_LEASE"):
        if env.get(key):
            assert env[key] not in proc.stdout + proc.stderr
    return [r["result"] for r in replies[1:]]


def result(reply):
    assert not reply["isError"], reply
    return json.loads(reply["content"][0]["text"])


@pytest.fixture
def detached():
    return {k: v for k, v in os.environ.items() if not k.startswith("SPAWNFLOW_")}


@pytest.fixture
def attached(tmp_path, detached):
    graph = tmp_path / "graph"
    work = tmp_path / "work"
    work.mkdir()
    script = tmp_path / "fake.py"
    # Exercise the lease path from inside an actual managed turn.
    launch = {"jsonrpc": "2.0", "id": 1, **call("spawn", task="leaf", name="leaf", key="review")}
    script.write_text(
        f"""\
import json, os, subprocess, sys, time
from pathlib import Path

if "delegate-now" in sys.argv[1]:
    proc = subprocess.run({MCP!r}, input={json.dumps(launch)!r} + "\\n", text=True,
                          capture_output=True, check=True, timeout=8,
                          env=dict(os.environ, PYTHONPATH={str(ROOT)!r}))
    response = json.loads(proc.stdout)["result"]
    assert not response["isError"]
    print(json.loads(response["content"][0]["text"])["name"])
elif "check-copy" in sys.argv[1]:
    print("copied" if Path.cwd() != Path({str(work.resolve())!r}) else "shared")
else:
    time.sleep(0.3)
    print("got update" if "follow-up" in sys.argv[1] else "finished")
"""
    )
    meta = start_daemon(
        graph, workdir=work, default_harness_spec="cmd:" + shlex.join([sys.executable, str(script)])
    )
    try:
        yield {
            **detached,
            "SPAWNFLOW_URL": meta["url"],
            "SPAWNFLOW_AGENT_ID": meta["root_agent_id"],
            "SPAWNFLOW_CONTROLLER": meta["controller"],
        }
    finally:
        stop_daemon(graph)


def test_plugin_handshake_and_detached_error(detached):
    config = json.loads((ROOT / "plugins/claude/.mcp.json").read_text())
    assert config["mcpServers"]["spawnflow"] == {"command": "spawnflow", "args": ["mcp"]}
    listing, failure, ping = exchange(
        detached, {"method": "tools/list"}, call("spawn", task="test", key="k"), {"method": "ping"}
    )
    tools = {t["name"]: t["inputSchema"] for t in listing["tools"]}
    assert set(tools) == {"spawnflow_spawn", "spawnflow_fork", "spawnflow_send", "spawnflow_wait"}
    assert all(not s["additionalProperties"] for s in tools.values())
    assert failure["isError"] and "spawnflow up" in failure["content"][0]["text"]
    assert ping == {}


@pytest.mark.parametrize("harness", ["claude", "codex:gpt-5.4", "pi:provider/model"])
def test_named_harness_forwarding(monkeypatch, harness):
    monkeypatch.setenv("SPAWNFLOW_URL", "http://localhost/graphs/example")
    monkeypatch.setenv("SPAWNFLOW_AGENT_ID", "agent")
    monkeypatch.setenv("SPAWNFLOW_LEASE", "test-lease")
    args = dict(task="review", key="review", harness=harness)

    def request(method, path, body):
        assert (method, path, body) == ("POST", "/spawn", {**args, "fork": True})
        return 200, {"id": "a1", "name": "reviewer", "lease": "test-lease"}

    monkeypatch.setattr(mcp, "_request", request)
    reply = mcp._dispatch(**call("fork", **args))
    assert result(reply["result"]) == {"id": "a1", "name": "reviewer"}


def test_launch_retry_fork_send_wait_and_lease(attached):
    first, again, branch, waited = exchange(
        attached,
        call("spawn", task="delegate-now", key="review", name="reviewer"),
        call("spawn", task="retry", key="review"),
        call("fork", task="check-copy", at="head", key="branch", name="branch"),
        call("wait", timeout=8),
    )
    child = result(first)
    assert result(again) == child
    assert not result(waited)["timed_out"]
    assert {a["id"] for a in result(waited)["agents"]} == {child["id"], result(branch)["id"]}
    cli = subprocess.run(
        [sys.executable, "-m", "spawnflow.cli.main", "spawn", "--key", "review", "retry"],
        env=attached,
        capture_output=True,
        text=True,
        timeout=8,
        check=True,
    )
    assert cli.stdout.strip() == f"{child['id']} (reviewer)"
    sent, poll, final = exchange(
        attached,
        call("send", target=child["id"], message="follow-up"),
        call("wait", targets=["reviewer"], timeout=0),
        call("wait", targets=[child["id"], "leaf"], timeout=5),
    )
    assert result(sent)["target"] == child["id"]
    assert result(poll)["timed_out"]
    assert result(poll)["agents"][0]["last_message"] is None
    assert not result(final)["timed_out"]
    assert {a["id"]: a["last_message"] for a in result(waited)["agents"]} == {
        child["id"]: "leaf",
        result(branch)["id"]: "copied",
    }
    assert [a["last_message"] for a in result(final)["agents"]] == ["got update", "finished"]


def test_reject_invalid_requests_and_stale_lease(attached):
    *failures, children = exchange(
        attached,
        call("spawn", task="missing key"),
        call("fork", task="bad key", key="  "),
        call("spawn", task="test", key="k", harness="cmd:echo"),
        call("spawn", task="test", key="k", profile="echo"),
        call("fork", task="test", key="k", harness="claude:--flag"),
        call("spawn", task="test", key="k", workdir="/tmp"),
        call("send", target="root", message="hello", extra=True),
        call("wait", timeout=True),
        call("wait", timeout=121),
        call("wait", targets=["root", "missing"]),
        call("wait", targets=[attached["SPAWNFLOW_CONTROLLER"]]),
        call("wait"),
    )
    assert all(r["isError"] for r in failures)
    assert result(children)["agents"] == []
    (stale,) = exchange(
        {**attached, "SPAWNFLOW_LEASE": "expired-lease"}, call("spawn", task="test", key="k")
    )
    assert stale["isError"] and "stale lease" in stale["content"][0]["text"]
    (denied,) = exchange({**attached, "SPAWNFLOW_CONTROLLER": "wrong-pin"}, call("wait"))
    assert denied["isError"]


def test_portable_mcp_and_cli_respect_same_engine_launch_veto(tmp_path):
    """Run the bundled shim without site packages inside a real worker lease."""
    graph = Graph.open(tmp_path / "run")
    agent = graph.spawn("local", "Try to delegate")

    class Worker:
        async def step(self, ctx):
            assert ctx.agent_id == agent.id
            shim = [sys.executable, "-IS", str(ctx.bin_dir / "spawnflow")]
            env = {**os.environ, **ctx.env}
            for tool in ("spawn", "fork"):
                req = {"jsonrpc": "2.0", "id": 1, **call(tool, task="child", key=tool)}
                response = await asyncio.to_thread(
                    subprocess.run,
                    [*shim, "mcp"],
                    env=env,
                    capture_output=True,
                    input=json.dumps(req) + "\n",
                    text=True,
                    check=True,
                    timeout=8,
                )
                reply = json.loads(response.stdout)["result"]
                assert reply["isError"] and "max depth" in reply["content"][0]["text"]
            direct = await asyncio.to_thread(
                subprocess.run,
                [*shim, "spawn", "child"],
                env=env,
                capture_output=True,
                text=True,
                timeout=8,
            )
            assert direct.returncode != 0 and "max depth" in direct.stderr
            return TurnResult(text="rejected")

    Flow({"local": AgentProfile(harness=Worker())}, hooks=[MaxDepth(0)]).run(graph)
    assert agent.last_message == "rejected" and not agent.children()
