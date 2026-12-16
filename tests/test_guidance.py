"""Guidance is explicit, portable, and never a graph message."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from spawnflow import (
    AgentProfile,
    BashHarness,
    ClaudeCodeHarness,
    CodexHarness,
    Flow,
    Graph,
    LLMResponse,
    Message,
    ShellHarness,
    TurnContext,
    TurnResult,
    bundled_skill_dir,
)
from spawnflow.harness import ensure_cli_shim
from spawnflow.skills import install_skill

TOPICS = ("protocol", "delegation", "coordination", "context", "map-reduce", "research")


def test_selection_and_skill_install(tmp_path):
    default = AgentProfile().preview_prompt("task")
    assert default == AgentProfile(guidance=["protocol"]).preview_prompt("task")
    assert default.sections == ("protocol",)
    assert "spawnflow --help" in default.instructions and "spawnflow idle" in default.instructions
    assert "spawnflow spawn --key" in default.instructions
    assert "Never use native subagents" in default.instructions
    assert "llm_query" not in default.instructions
    full = AgentProfile(guidance="full").preview_prompt("task")
    assert full.sections == TOPICS
    for path in install_skill(base_home=tmp_path):
        for name in TOPICS:
            ref = f"references/{name}.md"
            assert ref in path.read_text()
            text = (path.parent / ref).read_text().strip()
            assert text == (bundled_skill_dir() / ref).read_text().strip()
            assert full.instructions.count(text) == 1
    selected = AgentProfile(guidance=["research", "context", "research"], require_bash=False)
    preview = selected.preview_prompt("task")
    assert preview.sections == ("research", "context")
    assert preview.instructions == "\n\n".join(
        (bundled_skill_dir() / f"references/{name}.md").read_text().strip()
        for name in preview.sections
    )
    assert preview.prompt == "task"
    for bad in ("auto", "protocol", ["unknown"], ["../SKILL"]):
        with pytest.raises(ValueError, match="protocol.*delegation"):
            AgentProfile(guidance=bad)


@pytest.mark.parametrize("selection", ["none", []])
def test_empty_selection_is_not_minimal(selection):
    task = "  Keep this task unchanged.\n"
    profile = AgentProfile(harness=ShellHarness.codex(), guidance=selection)
    preview = profile.preview_prompt(task)
    assert preview.sections == () and preview.channel == "none"
    assert preview.instructions == "" and preview.prompt == task
    assert "bash" in AgentProfile(guidance=selection).system_prompt()
    assert AgentProfile(guidance=selection, require_bash=False).system_prompt() == ""
    assert (
        AgentProfile(guidance=selection, harness=BashHarness(require_bash=False)).system_prompt()
        == ""
    )


def test_bash_and_custom_harness_receive_separate_inputs(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: local\ndescription: Local review\n---\nPrivate skill body")
    seen = []

    class Model:
        async def complete(self, model, system, messages, tools, *, store):
            seen.append(system)
            return LLMResponse(text="", tool_call={"id": "1", "command": "spawnflow idle"})

    contexts = []

    class Custom:
        async def step(self, ctx):
            contexts.append(ctx)
            return TurnResult(text="ok")

    g = Graph.open(tmp_path / "graph")
    profiles = {
        "bash": AgentProfile(model="test", system="Role", guidance="none", skills=[skill]),
        "custom": AgentProfile(
            harness=Custom(), system="Role", guidance=["context"], skills=[skill]
        ),
    }
    for name in profiles:
        g.spawn(name, "task", name=name)
    Flow(profiles, llm=Model()).run(g)
    preview = profiles["bash"].preview_prompt("task")
    assert seen == [preview.instructions]
    assert preview.channel == "system" and preview.skill_catalog in seen[0]
    assert "Local review" in seen[0] and "Role" in seen[0]
    assert "Private skill body" not in seen[0] and "spawnflow --help" not in seen[0]
    (ctx,) = contexts
    assert ctx.system == "Role" and tuple(ctx.guidance) == ("context",)
    assert ctx.skills[0].path == skill.resolve()
    assert [m.text for m in ctx.messages] == ["task"]
    assert [m.text for m in g.agent("custom").messages()] == ["task", "ok"]


@pytest.mark.parametrize("selection", ["minimal", "full"])
def test_guidance_does_not_change_tools_or_lifecycle(tmp_path, selection):
    """Scripted smoke test of finishing, handing off to a peer and batching a query."""
    commands = {
        "solo": "spawnflow done",
        "writer": "spawnflow put result ready && spawnflow done",
        "reader": "spawnflow get result && spawnflow done",
        "batch": """spawnflow llm_query 'classify A,B' > labels && spawnflow done""",
    }

    class Script:
        async def complete(self, model, system, messages, tools, *, store):
            if not tools:
                assert messages[0].text == "classify A,B"
                return LLMResponse(text="A:1,B:2")
            assert ("## Map-reduce" in system) == (selection == "full")
            task = messages[0].text
            cmd = commands[task]
            if task == "reader" and not any(m.text == "ready" for m in messages):
                cmd = "spawnflow idle"
            return LLMResponse(text="", tool_call={"id": "call", "command": cmd})

    g = Graph.open(tmp_path / "graph")
    flow = Flow({"worker": AgentProfile(model="test", guidance=selection)}, llm=Script())
    reader = g.spawn("worker", "reader")
    flow.run(g)
    assert reader.state == "IDLE"
    g.spawn("worker", "solo")
    g.spawn("worker", "writer")
    batch = g.spawn("worker", "batch")
    flow.run(g)
    assert g.get("result") == "ready"
    reader.inject("ready")
    flow.run(g)
    assert all(a.state == "DONE" for a in g.agents())
    assert batch.read_file("labels").strip() == "A:1,B:2"


@pytest.mark.parametrize("kind", ["claude", "codex"])
def test_real_worker_argv_matches_preview_and_resume(tmp_path, kind):
    cli = tmp_path / "fake"
    cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "with open('argv.jsonl', 'a') as f: print(json.dumps(sys.argv[1:]), file=f)\n"
        """print('{"type":"thread.started","thread_id":"sid","session_id":"sid","result":"ok"}')\n"""
    )
    cli.chmod(0o755)
    harness = ClaudeCodeHarness if kind == "claude" else CodexHarness
    profile = AgentProfile(
        harness=harness(executable=str(cli)),
        guidance=["coordination", "protocol"],
        system='Literal {"user": "text"}',
    )
    preview = profile.preview_prompt("first")
    g = Graph.open(tmp_path / "graph")
    a = g.spawn("worker", "first", workdir=tmp_path)
    flow = Flow({"worker": profile})
    flow.run(g)
    a.inject("next")
    flow.run(g)
    first, second = map(json.loads, (tmp_path / "argv.jsonl").read_text().splitlines())
    if kind == "claude":
        assert preview.channel == "append-system"
        for argv in (first, second):
            denied = argv[argv.index("--disallowedTools") + 1].split(",")
            assert {"Agent", "Task", "TeamCreate", "TeamDelete", "SendMessage"} == set(denied)
        assert first[first.index("-p") + 1] == preview.prompt == "first"
        assert first[first.index("--append-system-prompt") + 1] == preview.instructions
        assert "--append-system-prompt" not in second
    else:
        assert preview.channel == "task-prefix"
        for argv in (first, second):
            assert {argv[i + 1] for i, opt in enumerate(argv) if opt == "--disable"} == {
                "multi_agent",
                "multi_agent_v2",
            }
        assert (
            first[-1] == preview.prompt == f"Instructions:\n{preview.instructions}\n\nTask:\nfirst"
        )
    assert "next" in second and "sid" in second
    assert all("spawnflow --help" not in arg for arg in second)


def test_stateless_start_fork_and_no_guidance(tmp_path):
    argv = [sys.executable, "-c", "import sys; print(sys.argv[-1])", "{prompt}"]
    ctx = TurnContext(
        agent_id="a",
        name="a",
        profile="p",
        workdir=tmp_path,
        system="Role",
        env={},
        bin_dir=tmp_path,
        messages=[Message(sha="", role="user", text="task")],
        parent_meta={"session_id": "parent"},
    )
    # A session ID alone is not evidence that a CLI can resume or fork.
    stateless = ShellHarness(start=argv)
    for meta in ({}, {"session_id": "old"}):
        ctx.meta = meta
        result = asyncio.run(stateless.step(ctx))
        assert (
            result.text
            == AgentProfile(harness=stateless, system="Role").preview_prompt("task").prompt
        )
    ctx.meta = {}
    # A graph fork starts with fresh guidance even if a legacy fork template is configured.
    assert asyncio.run(ShellHarness(start=argv, fork=["unexpected"]).step(ctx)).text == (
        AgentProfile(harness=stateless, system="Role").preview_prompt("task").prompt
    )

    g = Graph.open(tmp_path / "graph")
    cli = ShellHarness(
        start=[
            sys.executable,
            "-c",
            "import subprocess, sys; subprocess.run(['spawnflow', 'put', 'actual', sys.argv[1]], check=True)",
            "{prompt}",
        ]
    )
    g.spawn("plain", "unmodified")
    Flow({"plain": AgentProfile(harness=cli, guidance="none")}).run(g)
    assert g.get("actual") == "unmodified"


@pytest.mark.parametrize("kind,root", [("claude", ".claude"), ("codex", ".agents")])
def test_native_skill_avoids_duplicate_catalog(tmp_path, kind, root):
    skill = tmp_path / root / "skills" / "review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: review\ndescription: Review code\n---\nBody")
    profile = AgentProfile(harness=ShellHarness.from_spec(kind), skills=[skill], guidance="none")
    assert profile.preview_prompt("x", workdir=tmp_path).skill_catalog == ""
    assert "Review code" in profile.preview_prompt("x", workdir=tmp_path / "other").skill_catalog


def test_missing_skill_description_never_exposes_body(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nname: review\n---\nPrivate instruction")
    preview = AgentProfile(skills=[tmp_path], guidance="full").preview_prompt("test")
    assert "`review`" in preview.skill_catalog
    assert "Private instruction" not in preview.instructions


def test_offline_help_and_references_in_standalone_shim(tmp_path):
    shim = ensure_cli_shim(tmp_path / "bin") / "spawnflow"

    def run(*args):
        return subprocess.check_output(
            [sys.executable, "-I", "-S", shim, *args], cwd=tmp_path, env={}, text=True
        )

    assert "spawnflow <command> --help" in run("--help")
    spawn = " ".join(run("spawn", "-h").split())
    assert "original child" in spawn and "Example: spawnflow spawn" in spawn
    put = " ".join(run("put", "--help").split())
    assert "exit 1" in put and "Example: spawnflow put" in put
    assert "JSON object" in run("call", "--help")
    path = Path(run("skill", "path").strip())
    assert (path / "references/protocol.md").is_file()
    assert "references/protocol.md" in run("skill", "show")
