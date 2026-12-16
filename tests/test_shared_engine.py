"""Integration contracts for the shared Engine, using only local shell agents."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier
from typing import Any

import httpx
import pytest

from spawnflow import AgentProfile, Flow, Graph, LLMResponse, Message, ShellHarness, Usage
from spawnflow.api.protocol import PROTOCOL_VERSION


def _health(base: str) -> dict[str, Any]:
    response = httpx.get(f"{base}/health", timeout=2, trust_env=False)
    response.raise_for_status()
    return response.json()


@pytest.fixture
def daemon_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "daemon"
    for key in list(os.environ):
        if key.startswith("SPAWNFLOW_") or key.endswith("_API_KEY"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("SPAWNFLOW_DAEMON_HOME", str(home))
    yield home

    # A detached service may outlive its last client. Only signal this test's
    # daemon after matching the live instance to its private discovery record.
    state = home / "daemon.json"
    try:
        info = json.loads(state.read_text())
        health = _health(info["url"])
        assert health["instance_id"] == info["instance_id"]
        assert health["pid"] == info["pid"] > 1
        os.kill(info["pid"], signal.SIGTERM)
    except (FileNotFoundError, ProcessLookupError, httpx.ConnectError):
        pass  # Already shutting down on last detach.
    deadline = time.monotonic() + 5
    while state.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not state.exists(), "test daemon did not shut down"


def _run_client(path: Path, spec: str, ready: Barrier) -> None:
    graph = Graph.open(path)
    agent = graph.spawn("worker", "start", name=path.name)
    flow = Flow(profiles={"worker": AgentProfile(harness=ShellHarness.from_spec(spec))})
    ready.wait(timeout=10)
    flow.run(graph)
    assert agent.last_message == path.name, agent.last_message


def _reap(client: multiprocessing.Process) -> None:
    client.join(timeout=2)
    if client.is_alive():
        client.kill()
        client.join(timeout=2)
    client.close()


def test_cold_flows_share_engine_and_worker(tmp_path: Path, daemon_home: Path) -> None:
    # The first barrier races discovery. The second holds *both turns* after
    # their puts, so a shared KV namespace cannot pass by reading before a write.
    script = tmp_path / "worker.py"
    script.write_text(
        """\
import json, os, socket, subprocess, sys

port, name, prompt = sys.argv[1:]
if "read again" not in prompt:
    subprocess.run(["spawnflow", "put", "owner", name], check=True, stdout=subprocess.DEVNULL)
    with socket.create_connection(("127.0.0.1", int(port)), timeout=15) as conn:
        env = os.environ
        info = [name, env["SPAWNFLOW_URL"], env["SPAWNFLOW_AGENT_ID"], env.get("SPAWNFLOW_WORKER_ID")]
        conn.sendall((json.dumps(info) + "\\n").encode())
        conn.recv(1)  # The parent closes this gate to let the turn continue.
subprocess.run(["spawnflow", "get", "owner"], check=True)
"""
    )
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Barrier(2)
    with ExitStack() as stack:
        listener = stack.enter_context(socket.create_server(("127.0.0.1", 0)))
        listener.settimeout(12)
        port = str(listener.getsockname()[1])
        spec = "cmd:" + shlex.join([sys.executable, str(script), port, "{agent_name}"])
        clients = {}
        assert not (daemon_home / "daemon.json").exists()
        for name in ("alpha", "beta"):
            client = ctx.Process(target=_run_client, args=(tmp_path / name, spec, ready))
            client.start()
            stack.callback(_reap, client)
            clients[name] = client

        gates = {}
        urls = {}
        workers = {}
        for _ in clients:
            conn = stack.enter_context(listener.accept()[0])
            conn.settimeout(5)
            with conn.makefile("rb") as stream:
                name, url, aid, worker = json.loads(stream.readline())
            assert aid == Graph.open(tmp_path / name, readonly=True).agent(name).id
            gates[name], urls[name], workers[name] = conn, url, worker

        assert gates.keys() == clients.keys()
        for url in urls.values():
            assert re.fullmatch(r"http://[^/]+:\d+/graphs/[^/?#]+", url)
        assert urls["alpha"] != urls["beta"]
        assert workers["alpha"] and workers["alpha"] == workers["beta"]
        state = json.loads((daemon_home / "daemon.json").read_text())
        base = state["url"]
        assert {url.split("/graphs/")[0] for url in urls.values()} == {base}
        health = _health(base)
        assert health["pid"] == state["pid"]
        assert health["pid"] not in {c.pid for c in clients.values()}
        assert health["instance_id"] and health["instance_id"] == state["instance_id"]
        assert health["protocol"] == PROTOCOL_VERSION
        old = httpx.post(f"{urls['alpha']}/workers", json={"protocol": 1}, trust_env=False)
        assert old.status_code == 400 and "Incompatible worker" in old.json()["error"]
        assert health["graphs"] == health["active"] == 2
        assert health["workers"] == 1
        assert health["capacity"] >= health["active"]

        gates["alpha"].close()
        clients["alpha"].join(timeout=5)
        assert clients["alpha"].exitcode == 0
        after = _health(base)
        assert after["pid"] == health["pid"] and after["instance_id"] == health["instance_id"]
        assert after["active"] == 1

        # Inject while beta is leased. Its idle request must not swallow the
        # message; a second turn must read the original graph's value again.
        subprocess.run(
            [sys.executable, "-m", "spawnflow.cli.main", "send", "beta", "read again"],
            env={**os.environ, "SPAWNFLOW_URL": urls["beta"]},
            check=True,
            timeout=5,
        )
        gates["beta"].close()
        clients["beta"].join(timeout=5)
        assert clients["beta"].exitcode == 0
        for name in clients:
            graph = Graph.open(tmp_path / name, readonly=True)
            assert graph.get("owner") == name
            history = [(m.role, m.text) for m in graph.agent(name).messages()]
            expected = [("user", "start"), ("assistant", name)]
            if name == "beta":
                expected += [("user", "read again"), ("assistant", name)]
            assert history == expected


def test_overlapping_streams_charge_the_calling_graph(tmp_path: Path, daemon_home: Path) -> None:
    barrier = asyncio.Barrier(2)

    class LocalLLM:
        async def complete(
            self, model: str, system: str, messages: list[Message], tools: list, *, store: Any
        ) -> LLMResponse:
            task = messages[0].text.splitlines()[-1]
            await asyncio.wait_for(barrier.wait(), timeout=5)
            return LLMResponse(text=task, usage=Usage(input_tokens=int(task)))

    harness = ShellHarness.from_spec("cmd:spawnflow llm_query {prompt}")
    flow = Flow(profiles={"worker": AgentProfile(model="fake", harness=harness)}, llm=LocalLLM())
    graphs = [Graph.open(tmp_path / str(n)) for n in (11, 23)]
    agents = [g.spawn("worker", g.dir.name) for g in graphs]

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            for graph in graphs:
                group.create_task(flow.arun(graph))

    asyncio.run(run())
    assert [a.last_message for a in agents] == ["11", "23"]
    assert [g.usage().input_tokens for g in graphs] == [11, 23]
    assert [Graph.open(g.dir, readonly=True).usage().input_tokens for g in graphs] == [11, 23]
