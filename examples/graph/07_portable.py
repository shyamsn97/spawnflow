"""Run with uv run --frozen python examples/graph/07_portable.py. No API keys needed."""

from pathlib import Path
from tempfile import TemporaryDirectory

from spawnflow import AgentProfile, Flow, Graph, LLMResponse


class Repair:
    """Script just the model response. Bash and the workspace are real."""

    async def complete(self, model, system, messages, tools, *, store):
        assert [tool["function"]["name"] for tool in tools] == ["bash"]
        assert any("Read" in m.text and "broken" in m.text for m in messages)
        assert not any("later change" in m.text for m in messages)
        return LLMResponse(
            text="",
            tool_call={
                "id": "fix",
                "command": 'if [ "$(cat state)" = broken ]; then printf fixed > state; fi; spawnflow done',
            },
        )


def main(directory: Path) -> None:
    graph = Graph.open(directory)
    alice = graph.spawn("external", "Fix state", name="alice")
    state = alice.workdir / "state"
    state.write_text("broken")
    # For a real plugin run these calls come from host callbacks.
    read = alice.append(
        tool="Read", input={"file_path": "state"}, output=state.read_text(), call_id="r1"
    )
    state.write_text("later change")
    alice.append(tool="Edit", input={"file_path": "state", "new": "later change"}, output="ok")
    alice.set_done()

    # No external harness or session is needed after this point.
    reopened = Graph.open(directory)
    branch = reopened.agent("alice").fork(at=read.sha, profile="bash", task="Repair the file.")
    assert (branch.workdir / "state").read_text() == "broken"
    Flow({"bash": AgentProfile(client=Repair())}).run(reopened)
    assert branch.read_file("state") == "fixed"
    assert state.read_text() == "later change"
    print(f"At the fork: broken. Alice: {state.read_text()}. Bash: {branch.read_file('state')}.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp))
