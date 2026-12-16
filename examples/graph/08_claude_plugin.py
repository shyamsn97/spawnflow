"""Live Claude Code plugin → Spawnflow worker → offline fork → Bash.

    uv run --frozen python examples/graph/08_claude_plugin.py

Requires a signed-in Claude Code CLI. Claude usage may be billed. The worker
and Bash verifier run locally without a second model account.
"""

import argparse
import os
import re
import subprocess
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from spawnflow import AgentProfile, Budget, Flow, Graph, LLMResponse
from spawnflow.client.daemon import start_daemon, stop_daemon

PLUGIN = Path(__file__).resolve().parents[2] / "plugins/claude"
PROMPT = """Use the Spawnflow plugin's MCP tools in sequence:
1. Call spawnflow_spawn once with key "hash", name "hasher", task "Hash sample.txt".
   Omit harness and profile: the configured worker runs git hash-object sample.txt.
2. Call spawnflow_wait for hasher. If it times out, wait again.
3. Report its hash and stop. Do not run other tools or delegate again."""


def delegate(graph_dir: Path, work: Path) -> None:
    # Same attachment as `spawnflow up`, scoped to the Claude subprocess.
    pin = start_daemon(
        graph_dir, workdir=work, default_harness_spec="cmd:sh -c 'git hash-object sample.txt'"
    )
    try:
        subprocess.run(
            [
                "claude",
                "-p",
                PROMPT,
                "--plugin-dir",
                str(PLUGIN),
                "--no-session-persistence",
                "--permission-mode",
                "dontAsk",
                "--tools",
                "",
                "--allowedTools",
                "mcp__plugin_spawnflow_spawnflow__spawnflow_spawn",
                "mcp__plugin_spawnflow_spawnflow__spawnflow_wait",
            ],
            cwd=work,
            env={
                **os.environ,
                "SPAWNFLOW_URL": pin["url"],
                "SPAWNFLOW_CONTROLLER": pin["controller"],
                "SPAWNFLOW_AGENT_ID": pin["root_agent_id"],
                "ENABLE_TOOL_SEARCH": "false",
            },
            check=True,
            timeout=120,
        )
    finally:
        released = stop_daemon(graph_dir)  # `spawnflow down`, including on Claude failure.
    if not released:
        raise RuntimeError("Could not release the controller; refusing to fork offline.")


class VerifyHash:
    """Script only the model decision. Read the hash from inherited MCP evidence."""

    async def complete(self, model, system, messages, tools, *, store):
        for message in reversed(messages):
            if "spawnflow_wait" not in message.text:
                continue
            result = message.text.partition("Result:")[2]
            if match := re.search(r"\b[0-9a-f]{40}(?:[0-9a-f]{24})?\b", result):
                command = (
                    f'test "$(git hash-object sample.txt)" = {match[0]} && '
                    f"echo {match[0]} > verified.txt; spawnflow done"
                )
                return LLMResponse(text="", tool_call={"id": "verify", "command": command})
        raise RuntimeError("No worker hash in the inherited wait result")


def main(directory: Path, model: str | None = None) -> None:
    work, graph_dir = directory / "work", directory / "graph"
    work.mkdir()
    sample = work / "sample.txt"
    sample.write_text(f"sample {uuid4()}\n")
    delegate(graph_dir, work)

    # Claude has exited. Change the source to prove we restore the saved files.
    sample.write_text("later change\n")
    graph = Graph.open(graph_dir)
    root = graph.agent("root")
    children = root.children()
    if len(children) != 1 or children[0].name != "hasher":
        raise RuntimeError(
            "Expected one Spawnflow child. Check Claude's plugin and MCP permissions."
        )
    worker = children[0]
    heads = root.head, worker.head

    # Fork at the wait result, before Claude's final answer.
    messages = root.messages()
    waits = {
        c["id"]
        for m in messages
        for c in m.all_tool_calls
        if c["name"].endswith("__spawnflow_wait")
    }
    result = next(
        (m for m in reversed(messages) if m.call_id in waits and worker.last_message in m.text),
        None,
    )
    if not result or not worker.last_message:
        raise RuntimeError("No captured spawnflow_wait result for hasher.")
    point = next(node for node in root.history if result.sha in node.message_shas)
    branch = root.fork(
        at=point.sha,
        name="verify",
        profile="bash",
        task="Compare git hash-object sample.txt with the hash in the wait result. "
        "If equal, write only the hash to verified.txt. Run spawnflow done. Do not delegate.",
    )
    profile = AgentProfile(model=model) if model else AgentProfile(client=VerifyHash())
    Flow({"bash": profile}, hooks=[Budget(turns=5, root=branch)]).run(graph)

    assert branch.read_file("verified.txt").strip() == worker.last_message
    assert (root.head, worker.head) == heads
    assert sample.read_text() == "later change\n" and not (work / "verified.txt").exists()
    print(graph.format_tree())
    print(f"Verified {worker.last_message} in {branch.workdir} only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", help="Use a live model for Bash instead of the scripted verifier."
    )
    args = parser.parse_args()
    directory = Path(mkdtemp(prefix="spawnflow-plugin-")).resolve()
    print(f"Run directory: {directory}", flush=True)
    main(directory, args.model)
