"""flow.add_hook / remove_hook / has_hook: hooks attached to a stream that is already running."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from helpers import ScriptedFlow, StubLLM, first_user
from helpers import reasoning_repl as block

from rlmflow import Graph
from rlmflow.budget import Budget


class Recorder:
    def __init__(self):
        self.started = 0
        self.ended = 0
        self.nodes = 0
        self.steps = 0

    def start(self, flow, g):
        self.started += 1

    def on_node(self, flow, node):
        self.nodes += 1

    def before_step(self, flow, run):
        self.steps += 1

    def end(self, flow, g):
        self.ended += 1


def counting_flow(limits):
    """Each task loops ``x = 1`` until it has answered ``limits[task]`` times, then submits."""
    counts = {}

    def respond(messages):
        q = first_user(messages)
        counts[q] = counts.get(q, 0) + 1
        if counts[q] >= limits.get(q, 10**9):
            return block(f"submit('{q}-done')")
        return block("x = 1")

    llm = StubLLM(respond)
    llm.last_usage = SimpleNamespace(input_tokens=60, output_tokens=40)
    return ScriptedFlow(llm)


def test_add_hook_gives_a_run_created_mid_stream_its_own_budget():
    flow = counting_flow({"b": 6})
    g = Graph()
    rb = g.start("b", agent="default")
    late = {}

    async def run():
        try:
            async for _ in flow.stream(g):
                if not late:
                    # A run launched after the stream opened gets its own scoped budget.
                    late["a"] = g.start("a", agent="default")
                    flow.add_hook(g, Budget(tokens=150, root=late["a"]))
        finally:
            await flow.aclose()

    asyncio.run(run())
    assert late["a"].final_result() == {"stopped": "budget spent"}
    assert rb.final_result() == "b-done"


def test_add_and_remove_hook_from_another_thread():
    flow = counting_flow({"t": 6})
    g = Graph()
    g.start("t", agent="default")
    removed, kept = Recorder(), Recorder()
    seen = {"nodes": 0}

    async def run():
        try:
            async for _ in flow.stream(g):
                seen["nodes"] += 1
                if seen["nodes"] == 1:
                    await asyncio.to_thread(flow.add_hook, g, removed)
                    flow.add_hook(g, kept)
                    assert removed.started == 1 and kept.started == 1
                    assert flow.has_hook(g, removed) and flow.has_hook(g, kept)
                elif seen["nodes"] == 3:
                    await asyncio.to_thread(flow.remove_hook, g, removed)
                    assert removed.ended == 1 and not flow.has_hook(g, removed)
                    removed.frozen = (removed.nodes, removed.steps)
        finally:
            await flow.aclose()

    asyncio.run(run())
    assert removed.started == 1 and removed.ended == 1
    assert (removed.nodes, removed.steps) == removed.frozen
    assert kept.started == 1 and kept.ended == 1  # ended when the stream ended
    assert kept.nodes > removed.nodes and kept.steps > removed.steps


def test_add_hook_errors():
    flow = counting_flow({"t": 3})
    g = Graph()
    g.start("t", agent="default")

    class Broken:
        def start(self, flow, g):
            raise RuntimeError("cannot start")

    with pytest.raises(RuntimeError, match="not streaming"):
        flow.add_hook(g, Recorder())

    async def run():
        try:
            async for _ in flow.stream(g):
                hook = Recorder()
                flow.add_hook(g, hook)
                with pytest.raises(ValueError, match="already attached"):
                    flow.add_hook(g, hook)
                broken = Broken()
                with pytest.raises(RuntimeError, match="cannot start"):
                    flow.add_hook(g, broken)
                assert not flow.has_hook(g, broken)
                with pytest.raises(ValueError, match="not attached"):
                    flow.remove_hook(g, Recorder())
                return
        finally:
            await flow.aclose()

    asyncio.run(run())
    assert not flow.has_hook(g, Recorder())


@pytest.mark.parametrize("remove", [False, True])
def test_removed_time_budget_does_not_stop_its_run(remove):
    def respond(messages):
        time.sleep(0.15)
        count = sum(1 for m in messages if m["role"] == "assistant")
        return block("submit('a-done')") if count >= 4 else block("x = 1")

    flow = ScriptedFlow(StubLLM(respond))
    g = Graph()
    ra = g.start("a", agent="default")
    budget = Budget(seconds=0.3, root=ra)

    async def run():
        try:
            async for _ in flow.stream(g):
                if not flow.has_hook(g, budget) and not getattr(run, "added", False):
                    run.added = True
                    flow.add_hook(g, budget)
                    if remove:
                        flow.remove_hook(g, budget)
        finally:
            await flow.aclose()

    asyncio.run(run())
    if remove:
        assert ra.final_result() == "a-done"
    else:
        assert ra.final_result() == {"stopped": "time budget spent"}
