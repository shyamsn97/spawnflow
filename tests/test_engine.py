"""Deterministic scheduler and transport contracts; no model calls."""

import asyncio
import json
from collections import Counter

import httpx
import pytest

from spawnflow import AgentProfile, Flow, Graph, NodeState, Server, ShellHarness, TurnResult
from spawnflow.engine.engine import Engine
from spawnflow.engine.scheduler import Peer


def test_idle_graphs_and_global_capacity(tmp_path):
    async def check():
        engine = Engine("http://local", 8, lambda: None)
        scheduler = engine.scheduler
        worker = Peer("local", 20)
        scheduler.workers.add(worker)
        before = asyncio.all_tasks()
        for i in range(100):
            engine.attach(dict(path=tmp_path / str(i), pin=True))
        await asyncio.sleep(0)
        assert asyncio.all_tasks() == before
        assert not scheduler.ready and not scheduler.leases and worker.out.empty()
        owners = list(engine.graphs.values())
        for owner in owners[:2]:
            for i in range(10):
                owner.graph.spawn("worker", str(i))

        seen = Counter()
        peak = 0
        for i in range(20):
            turn = await asyncio.wait_for(worker.out.get(), 2)
            owner = scheduler.leases[turn["lease_id"]].run.owner
            seen[owner.id] += 1
            assert abs(seen[owners[0].id] - seen[owners[1].id]) <= 1
            assert len(scheduler.leases) <= 8
            peak = max(peak, len(scheduler.leases))
            if i < 7:
                continue
            lease = next(iter(scheduler.leases.values()))
            lease.run.owner.lease(lease.id, "commit", {"wants_idle": True})
        assert peak == 8
        for owner in owners:
            engine.release(owner, None)
        assert not scheduler.leases and not scheduler.ready

    asyncio.run(check())


def test_replayed_receipt_and_fenced_worker_loss(tmp_path):
    async def check():
        engine = Engine("http://local", 1, lambda: None)
        worker = Peer("local", 1)
        engine.scheduler.workers.add(worker)
        config = dict(path=tmp_path, pin=True)
        owner = engine.graphs[engine.attach(config)["graph_id"]]
        a = owner.graph.spawn("p", "task")
        first = (await worker.out.get())["lease_id"]
        receipt = owner.lease(first, "commit", {"text": "first", "usage": {"in": 11}})
        assert owner.lease(first, "commit", {}) == receipt
        second = (await worker.out.get())["lease_id"]
        engine.scheduler.disconnect(worker)
        assert a.state == NodeState.IDLE
        for action in ("commit", "node", "heartbeat"):
            with pytest.raises(RuntimeError, match="stale lease"):
                owner.lease(second, action, {})
        engine.release(owner, None)
        reopened = engine.graphs[engine.attach(config)["graph_id"]]
        assert reopened.lease(first, "commit", {}) == receipt
        assert reopened.graph.agent(a.id).steps == 1
        assert reopened.graph.usage().input_tokens == 11
        engine.release(reopened, None)

    asyncio.run(check())


def test_recovery_does_not_repeat_an_interrupted_turn(tmp_path):
    graph = Graph.open(tmp_path)
    agent = graph.spawn("worker", "submit exactly once")
    attempts = tmp_path / ".attempts"
    attempts.mkdir()
    (attempts / "unfinished.pending").write_text(agent.id)
    flow = Flow({"worker": AgentProfile(harness=ShellHarness.from_spec("cmd:false"))})
    flow.run(graph)
    assert agent.state == NodeState.IDLE
    assert agent.steps == 0
    assert "interrupted turn" in graph.events()[-1].data["reason"]


def test_replay_to_live_without_duplicates(tmp_path):
    graph = Graph.open(tmp_path)
    agent = graph.spawn("worker", "task")
    agent.inject("first")
    with Server(graph) as server, httpx.Client(timeout=3, trust_env=False) as client:
        with client.stream("GET", server.url + "/events?since=1") as response:
            response.raise_for_status()
            events = (
                json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")
            )
            assert next(events)["seq"] == 2
            agent.inject("second")
            assert next(events)["seq"] == 3
        with client.stream("GET", server.url + "/events?since=2") as response:
            assert json.loads(next(response.iter_lines())[6:])["data"]["text"] == "second"


def test_cancel_releases_the_writer_and_cancels_the_harness(tmp_path):
    async def check():
        graph = Graph.open(tmp_path)
        agent = graph.spawn("p", "go")
        started, cancelled = asyncio.Event(), asyncio.Event()

        class Waiting:
            async def step(self, ctx):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        flow = Flow({"p": AgentProfile(harness=Waiting())})
        task = asyncio.create_task(flow.arun(graph))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set() and not flow.running(graph)
        agent.inject("resume")
        assert agent.steps == 0 and agent.messages()[-1].text == "resume"

    asyncio.run(check())


def test_python_hook_and_tool_reenter_owner(tmp_path):
    graph = Graph.open(tmp_path)
    parent = graph.spawn("p", "parent")
    seen = []

    class Hook:
        def start(self, flow, g):
            seen.append("start")

        async def before_step(self, flow, agent):
            seen.append(agent.name)

        def before_launch(self, flow, agent, task, profile):
            assert agent.id == parent.id and task == "trial" and profile == "p"
            seen.append("launch")

        def after_event(self, flow, event):
            assert flow.graph_for(event) is graph

        def end(self, flow, g):
            seen.append("end")

    def spawn_trial(_caller):
        assert _caller == parent.id
        return graph.spawn("p", "trial", name="child", parent=parent, meta={"base": 42}).id

    class Harness:
        async def step(self, ctx):
            if ctx.agent_id == parent.id:
                async with httpx.AsyncClient(trust_env=False) as client:
                    response = await client.post(
                        ctx.env["SPAWNFLOW_URL"] + "/tool/spawn_trial",
                        json={},
                        headers={
                            "X-RLM-Agent-Id": parent.id,
                            "X-Spawnflow-Lease": ctx.env["SPAWNFLOW_LEASE"],
                        },
                    )
                    response.raise_for_status()
            else:
                assert ctx.meta["base"] == 42
            return TurnResult(text="ok")

    flow = Flow(
        {"p": AgentProfile(harness=Harness())}, hooks=[Hook()], tools={"spawn_trial": spawn_trial}
    )
    flow.run(graph)
    assert seen == ["start", parent.name, "launch", "child", "end"]
    assert parent.children()[0].last_message == "ok"
