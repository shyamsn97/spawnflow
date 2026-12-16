"""Harness rounds and caller-attributed usage are what Budget can see."""

from types import SimpleNamespace

import pytest

from spawnflow import AgentProfile, Budget, Flow, Graph, LLMResponse, TurnResult, Usage
from spawnflow.engine.capture import _host_usage
from spawnflow.graph.types import Message
from spawnflow.hooks.budget import BUDGET_WARN_TEXT


class Script:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0

    async def complete(self, model, system, messages, tools, *, store):
        self.calls += 1
        return self.handler(messages, self.calls)


def _bash(command, usage):
    return LLMResponse(text="", tool_calls=({"id": "call", "command": command},), usage=usage)


def test_recorded_batch_is_not_a_turn_and_cache_is_not_added(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    worker = graph.spawn("worker", "go", name="worker")
    other = graph.spawn("worker", "elsewhere", name="other")
    worker.append("echo recorded", "ok")
    worker.commit_step(
        [],
        base_msg_count=len(worker.head.message_shas),
        usage=Usage(input_tokens=3, output_tokens=1, cached_tokens=9, cost_usd=0.2),
    )
    assert worker.steps == 2 and worker.turns == 1
    assert worker.usage.total_tokens == 4 and worker.usage.cached_tokens == 9
    branch = worker.fork(task="continue")
    assert branch.turns == 0 and branch.steps == 0

    graph.add_usage(Usage(input_tokens=5, cost_usd=0.1), worker.id)
    graph.add_usage(Usage(input_tokens=7), other.id)
    graph.add_usage(Usage(input_tokens=11))
    assert worker.usage.input_tokens == 8
    assert graph.usage([worker]).total_tokens == 9
    assert graph.usage().total_tokens == 27

    flow = SimpleNamespace(elapsed=lambda graph: 0)
    assert Budget(tokens=9, root=worker).spent(flow, graph)
    assert not Budget(tokens=10, root=worker).spent(flow, graph)
    assert Budget(tokens=20).spent(flow, graph)
    assert _host_usage("nope") is None
    assert _host_usage({"input_tokens": "many"}) is None


def test_turn_cap_allows_the_last_round_then_stops(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    worker = graph.spawn("worker", "go", name="worker")
    worker.append("echo recorded", "ok")

    def handler(messages, n):
        return _bash("true", Usage(input_tokens=10, output_tokens=1, cached_tokens=4))

    model = Script(handler)
    Flow(
        {"worker": AgentProfile(model="scripted", client=model)},
        hooks=[Budget(turns=2)],
    ).run(graph)
    assert model.calls == 2
    assert worker.turns == 2 and worker.steps == 3
    assert worker.usage.total_tokens == 22 and worker.usage.cached_tokens == 8


@pytest.mark.parametrize("scoped", [False, True])
def test_concurrent_workers_reserve_only_the_remaining_turns(tmp_path, scoped):
    graph = Graph.open(tmp_path / "graph")
    root = graph.spawn("worker", "go", name="root")
    root.commit_step([], base_msg_count=1, wants_idle=True)
    for i in range(4):
        graph.spawn("worker", "go", name=f"child{i}", parent=root)
    sibling = graph.spawn("worker", "elsewhere", name="sibling")
    calls = []

    class Worker:
        async def step(self, ctx):
            calls.append(ctx.name)
            return TurnResult(text="done")

    # One committed turn leaves exactly one slot, even before any worker replies.
    Flow(
        {"worker": AgentProfile(harness=Worker(), snapshot_workdir=False)},
        concurrency=5,
        hooks=[Budget(turns=2, root=root if scoped else None)],
    ).run(graph)
    assert sum(a.turns for a in root.subtree()) == 2
    assert sibling.turns == int(scoped)
    assert len(calls) == 1 + int(scoped)
    assert sum(m.text == BUDGET_WARN_TEXT for a in graph.agents() for m in a.messages()) == 1


def test_legacy_turns_exclude_event_only_recordings(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    agent = graph.spawn("worker", "go")
    # Older graphs marked recordings on the event only, not on the step node.
    agent.commit_step([], base_msg_count=1, event_data={"recorded": True})
    agent.commit_step([], base_msg_count=1)
    record = graph.store.read_agent(agent.id)
    del record["turns"]
    graph.store.write_agent(agent.id, record)

    legacy = Graph.open(graph.dir, readonly=True).agent(agent.id)
    assert legacy.steps == 2 and legacy.turns == 1
    assert graph.store.read_agent(agent.id) == record
    resumed = Graph.open(graph.dir).agent(agent.id)
    resumed.commit_step([], base_msg_count=1)
    assert Graph.open(graph.dir).agent(agent.id).turns == 2


def test_whole_graph_budget_includes_unattributed_usage(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    worker = graph.spawn("worker", "go", name="worker")
    graph.add_usage(Usage(input_tokens=100))

    def handler(messages, n):
        return _bash("true", Usage(input_tokens=1))

    model = Script(handler)
    Flow(
        {"worker": AgentProfile(model="scripted", client=model)},
        hooks=[Budget(tokens=50, turns=4)],
    ).run(graph)
    assert model.calls == 1 and worker.turns == 1


def test_scoped_budget_ignores_siblings_and_unattributed_usage(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    worker = graph.spawn("worker", "go", name="worker")
    other = graph.spawn("worker", "elsewhere", name="other")
    other.set_idle()
    graph.add_usage(Usage(input_tokens=100), other.id)
    graph.add_usage(Usage(input_tokens=100))

    def handler(messages, n):
        return _bash("true", Usage(input_tokens=10, output_tokens=1))

    model = Script(handler)
    Flow(
        {"worker": AgentProfile(model="scripted", client=model)},
        hooks=[Budget(tokens=10, turns=5, root=worker)],
    ).run(graph)
    assert worker.turns == 2 and worker.usage.input_tokens == 20
    assert other.usage.input_tokens == 100 and graph.usage().input_tokens == 220


def test_llm_query_is_charged_to_the_caller(tmp_path):
    graph = Graph.open(tmp_path / "graph")
    worker = graph.spawn("worker", "go", name="worker")
    seen = []

    def handler(messages: list[Message], n: int):
        if any(message.text == "Classify this" for message in messages):
            seen.append("query")
            return LLMResponse(
                text="yes", usage=Usage(input_tokens=8, output_tokens=2, cost_usd=0.4)
            )
        seen.append("bash")
        if seen.count("bash") == 1:
            command = """spawnflow call llm_query '{"prompt":"Classify this"}'"""
            return _bash(command, Usage(input_tokens=3, output_tokens=1))
        return _bash("spawnflow done", Usage(input_tokens=1, output_tokens=1))

    model = Script(handler)
    Flow(
        {"worker": AgentProfile(model="scripted", client=model)},
        hooks=[Budget(tokens=10, turns=4, root=worker)],
    ).run(graph)
    assert seen == ["bash", "query", "bash"]
    assert worker.turns == 2
    assert worker.usage.input_tokens == 12
    assert worker.usage.output_tokens == 4
    assert worker.usage.cost_usd == 0.4
    assert graph._extra_usage.total_tokens == 0
