"""Edge-case tests for OpenAI Responses API, BadRequest recovery, multi-tool calls, and incomplete replies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spawnflow import (
    AgentProfile,
    BadRequestError,
    Flow,
    Graph,
    LLMResponse,
    Message,
    NodeState,
    Usage,
)
from spawnflow.graph import ObjectStore
from spawnflow.harness.llm import _parse_bash_args, _to_responses_input


def test_add_hooks_only_changes_future_runs(tmp_path: Path) -> None:
    seen = []

    class Hook:
        def start(self, flow, graph):
            seen.append(self)
            if self is first and len(seen) == 1:
                flow.add_hooks(later)
                assert not flow.has_hook(graph, later)

    first, second, existing, last, later = (Hook() for _ in range(5))
    flow = Flow({"peer": AgentProfile(model="offline")}, hooks=[existing])
    assert flow.add_hooks().add_hooks(first, second, prepend=True).add_hooks(last) is flow
    flow.run(Graph.open(tmp_path / "one"))
    assert seen == [first, second, existing, last]
    flow.run(Graph.open(tmp_path / "two"))
    assert seen[4:] == [first, second, existing, last, later]
    assert flow.add_hooks(last).hooks.count(last) == 2


def test_parse_bash_args_handles_bad_json() -> None:
    bad = _parse_bash_args("{not json", "tc_1")
    assert bad["invalid"]
    non_obj = _parse_bash_args("[1, 2, 3]", "tc_2")
    assert non_obj["invalid"]
    good = _parse_bash_args('{"command": "ls", "timeout": 15}', "tc_3")
    assert good == {"id": "tc_3", "command": "ls", "timeout": 15}


def test_responses_input_preserves_reasoning_and_multi_tool_calls(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "s")
    msgs = [
        Message(sha="1", role="user", text="hi"),
        Message(
            sha="2",
            role="assistant",
            text="running two commands",
            tool_calls=(
                {"id": "c1", "command": "echo 1"},
                {"id": "c2", "command": "echo 2"},
            ),
            reasoning_items=({"type": "reasoning", "id": "r1", "encrypted_content": "abc"},),
        ),
        Message(sha="3", role="tool", text="1", call_id="c1"),
        Message(sha="4", role="tool", text="2", call_id="c2"),
    ]
    items = _to_responses_input(msgs, store)
    types = [it.get("type") or it.get("role") for it in items]
    assert types == [
        "user",
        "reasoning",
        "assistant",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]


def test_bad_request_recovery_strips_reasoning_and_retries(tmp_path: Path) -> None:
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", task="Recover from 400")

    class Flaky400LLM:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(
            self,
            model: str,
            system: str,
            messages: list[Message],
            tools: list[dict[str, Any]],
            *,
            store: ObjectStore,
        ) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="",
                    tool_calls=({"id": "c1", "command": "echo step1"},),
                    reasoning_items=({"type": "reasoning", "id": "r1", "encrypted_content": "x"},),
                    usage=Usage(input_tokens=5, output_tokens=5),
                )
            if self.calls == 2:
                raise BadRequestError("corrupt encrypted reasoning item")
            # After recovery, reasoning_items must be stripped
            assert all(not m.reasoning_items for m in messages)
            return LLMResponse(
                text="recovered",
                tool_calls=({"id": "c2", "command": "spawnflow idle"},),
            )

    llm = Flaky400LLM()
    flow = Flow(profiles={"worker": AgentProfile(model="flaky")}, llm=llm)
    flow.run(g)

    assert llm.calls == 3
    assert root.state == NodeState.IDLE


def test_multi_tool_calls_and_incomplete_continuation(tmp_path: Path) -> None:
    g = Graph.open(tmp_path / "run")
    root = g.spawn("worker", task="Incomplete then multi-tool")

    class MultiLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(
            self,
            model: str,
            system: str,
            messages: list[Message],
            tools: list[dict[str, Any]],
            *,
            store: ObjectStore,
        ) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(text="cut off mid-senten", incomplete=True)
            return LLMResponse(
                text="both tools",
                tool_calls=(
                    {"id": "c1", "command": "echo A > a.txt"},
                    {"id": "c2", "command": "echo B > b.txt && spawnflow idle"},
                ),
            )

    llm = MultiLLM()
    flow = Flow(profiles={"worker": AgentProfile(model="multi")}, llm=llm)
    flow.run(g)

    assert llm.calls == 2
    assert root.state == NodeState.IDLE
    assert (root.workdir / "a.txt").read_text().strip() == "A"
    assert (root.workdir / "b.txt").read_text().strip() == "B"
