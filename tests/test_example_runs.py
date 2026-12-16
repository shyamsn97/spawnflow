"""Run the example entry points against the real Engine without a provider or GPU."""

import json
import sys
from functools import partial

from spawnflow import AgentProfile, Flow, Graph, LLMResponse


def bash(command):
    return LLMResponse(text="", tool_call={"id": "call", "command": command})


def test_boids_shared_workspace_and_atomic_claim(tmp_path):
    """Test coordination only; rendering quality needs a real generated app."""
    from examples.coding.boids.boids import PEERS

    class Script:
        async def complete(self, model, system, messages, tools, *, store):
            return bash("""
if spawnflow put claim/index.html --if-absent "$SPAWNFLOW_AGENT_ID"; then
  echo "$SPAWNFLOW_AGENT_ID" >> owners
fi
spawnflow idle""")

    graph = Graph.open(tmp_path / "graph")
    for name in PEERS:
        graph.spawn("peer", "claim", name=name, workdir=tmp_path / "app")
    Flow({"peer": AgentProfile(model="test")}, llm=Script(), concurrency=len(PEERS)).run(graph)
    owner = graph.get("claim/index.html")
    assert owner in {a.id for a in graph.agents()}
    assert (tmp_path / "app" / "owners").read_text().splitlines() == [owner]


def test_shepherd_rewind_and_resume(tmp_path, monkeypatch):
    from examples.shepherd import shepherd

    class Script:
        async def complete(self, model, system, messages, tools, *, store):
            if model == "planner":
                if any("branches have played" in m.text for m in messages):
                    return bash(
                        "spawnflow put pick/decision 'Picked branch_0: solved' && spawnflow idle"
                    )
                return bash("""echo '[{"rewind":7},{"rewind":8}]' > plans.json && spawnflow idle""")
            # Both branches start in the original worker's snapshot history.
            commands = [
                "4 3 up",
                "3 3 up",
                "5 4 left",
                "4 2 down",
                "5 2 down",
                "5 8 right",
                "6 10 up",
            ]
            if any("rewound 8" in m.text for m in messages):
                commands.insert(0, "3 1 right")
            move = sum("play.py step " in str(m.tool_calls) for m in messages)
            if move == len(commands):
                return bash("spawnflow idle")
            return bash(f"python3 play.py step {commands[move]}")

    output = tmp_path / "shepherd"
    monkeypatch.setattr(shepherd, "Flow", partial(Flow, llm=Script()))
    monkeypatch.setattr(
        sys, "argv", ["shepherd", "--model", "planner", "--branches", "2", "--out-dir", str(output)]
    )
    shepherd.main()
    graph = Graph.open(output, readonly=True)
    assert graph.get("pick/decision").startswith("Picked branch_0")
    assert graph.agent("shepherd").steps == 2
    for name in ("branch_0", "branch_1"):
        assert json.loads(graph.agent(name).read_file("state.json"))["solved"]


def test_autoresearch_trial_lineage(tmp_path, monkeypatch):
    from examples.autoresearch import run

    calls = []

    def submit(config, *, path, slug, n, run_id):
        assert "trial change" in (path / "train.py").read_text()
        calls.append((slug, n))
        return {"status": "succeeded", "val_bpb": 0.9}

    class Script:
        async def complete(self, model, system, messages, tools, *, store):
            if model == "planner":
                return bash(
                    """spawnflow call spawn_trial '{"name":"candidate","hypothesis":"test"}'; spawnflow idle"""
                )
            return bash("""echo '# trial change' >> train.py
spawnflow call submit_trial "{\\"workdir\\":\\"$PWD\\",\\"agent\\":\\"$SPAWNFLOW_AGENT_ID\\"}"
spawnflow idle""")

    output = tmp_path / "research"
    monkeypatch.setattr(run, "Flow", partial(Flow, llm=Script()))
    monkeypatch.setattr(run.modal_runner, "preflight", lambda cfg: None)
    monkeypatch.setattr(run.modal_runner, "submit", submit)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--out-dir",
            str(output),
            "--model",
            "planner",
            "--implementer-model",
            "worker",
            "--max-submissions",
            "1",
        ],
    )
    run.main()
    graph = Graph.open(output / "graph", readonly=True)
    assert calls == [("candidate", 1)]
    agent = graph.agent("candidate")
    assert agent.parent_id == graph.agent("planner").id
    assert agent.meta["trials"] == ["t001"]
    trial = json.loads(graph.get("trials/t001"))
    assert trial["parent_archive_ref"] == agent.meta["base_archive_ref"] == "archive/baseline"
    assert (output / trial["archive_ref"] / "train.py").is_file()
