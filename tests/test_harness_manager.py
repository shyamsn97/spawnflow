"""Tests for ShellHarness, first-class llm_query, skill install, and `spawnflow up/wait/down`."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from spawnflow import AgentProfile, Flow, Graph, Server, ShellHarness, Usage, llm_query
from spawnflow.daemon import format_exports, install_skill, start_daemon, stop_daemon


def test_shell_harness_from_spec() -> None:
    c = ShellHarness.from_spec("claude:opus")
    assert c.start[0] == "claude"
    assert "--model" in c.start and "opus" in c.start
    assert c.resume is not None and "--resume" in c.resume
    assert c.fork is None

    x = ShellHarness.from_spec("codex:gpt-5.4")
    assert x.start[:2] == ["codex", "exec"]
    assert "-m" in x.start and "gpt-5.4" in x.start
    assert x.resume is not None and x.resume[:3] == ["codex", "exec", "resume"]
    assert x.fork is None

    custom = ShellHarness.from_spec("cmd:echo hello")
    assert custom.start == ["echo", "hello", "{prompt}"]


def test_shell_harness_flow_stream_and_resume_fork(tmp_path: Path) -> None:
    """ShellHarness runs a CLI script inside Tau-style `flow.stream(g)`, preserving session_id & nodes."""
    mock_cli = tmp_path / "mock_cli.py"
    mock_cli.write_text(
        """\
import json, os, sys
mode = sys.argv[1]
sid = sys.argv[2] if mode in ("resume", "fork") else ""
prompt = sys.argv[-1]
new_sid = sid if mode == "resume" else f"sid_{os.environ.get('SPAWNFLOW_AGENT_ID', 'x')}_{mode}"
print(json.dumps({"sid": new_sid, "cmd": f"mock_{mode}", "out": f"ran:{prompt[:40]}", "in_tok": 12, "out_tok": 5}))
""",
        encoding="utf-8",
    )

    def _parse(line: str, ctx: Any, state: dict[str, Any]) -> None:
        ev = json.loads(line)
        state["session_id"] = ev["sid"]
        state["text"] = ev["out"]
        state["usage"] = Usage(input_tokens=ev["in_tok"], output_tokens=ev["out_tok"])
        ctx.record_node(ev["cmd"], ev["out"], "")

    h = ShellHarness(
        start=[sys.executable, str(mock_cli), "start", "{prompt}"],
        resume=[sys.executable, str(mock_cli), "resume", "{session_id}", "{prompt}"],
        fork=[sys.executable, str(mock_cli), "fork", "{parent_session_id}", "{prompt}"],
        parse_line=_parse,
    )

    work = tmp_path / "work"
    work.mkdir()
    g = Graph.open(tmp_path / "graph")
    a = g.spawn("worker", "first task", name="w1", workdir=work)
    flow = Flow(profiles={"worker": AgentProfile(harness=h)}, concurrency=2)

    events: list[str] = []

    async def _run() -> None:
        async for ev in flow.stream(g):
            events.append(ev.kind)

    asyncio.run(_run())
    assert "step" in events
    assert g.agent(a.id).meta["session_id"] == f"sid_{a.id}_start"
    assert g.usage().input_tokens == 12
    assert g.usage().output_tokens == 5

    # Now resume w1 and fork w2 from w1
    g.agent(a.id).inject("second task")
    child = g.agent(a.id).fork(name="w2", task="forked task")
    asyncio.run(_run())
    assert g.agent(a.id).meta["session_id"] == f"sid_{a.id}_start"
    assert g.agent(child.id).meta["session_id"] == f"sid_{child.id}_start"


def test_server_llm_query_and_cli_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`llm_query` routes through Server `/tool/llm_query`, records usage on Graph, and supports piped CLI."""
    import spawnflow.query as lq_mod

    def _fake_direct(
        prompt: str, *, model: str | None = None, system: str = "", timeout: float = 120.0
    ):
        return f"ECHO({model or 'default'}): {prompt.strip()}", Usage(
            input_tokens=20, output_tokens=7, cost_usd=0.001
        )

    monkeypatch.setattr(lq_mod, "direct_llm_query", _fake_direct)

    g = Graph.open(tmp_path / "graph")
    root = g.spawn("root", "root", name="root", workdir=tmp_path)
    srv = Server(g).start()
    try:
        monkeypatch.setenv("SPAWNFLOW_URL", srv.url)
        monkeypatch.setenv("SPAWNFLOW_AGENT_ID", root.id)

        # 1. Python helper
        ans = llm_query("hello world", model="gpt-5.4-mini")
        assert ans == "ECHO(gpt-5.4-mini): hello world"
        assert g.usage().input_tokens == 20
        assert g.usage().output_tokens == 7

        # 2. CLI with piped stdin
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "spawnflow.cli.main",
                "llm_query",
                "--model",
                "gpt-5.4-mini",
                "Summarize:",
            ],
            input="line one\nline two\n",
            capture_output=True,
            text=True,
            env={**os.environ, "SPAWNFLOW_URL": srv.url, "SPAWNFLOW_AGENT_ID": root.id},
            check=True,
        )
        assert "ECHO(gpt-5.4-mini): Summarize:" in proc.stdout
        assert "line one" in proc.stdout
        assert g.usage().input_tokens == 40
    finally:
        srv.close()


def test_skill_install(tmp_path: Path) -> None:
    installed = install_skill("all", base_home=tmp_path)
    assert len(installed) == 3
    for p in installed:
        assert p.is_file()
        assert "spawnflow up" in p.read_text(encoding="utf-8")


def test_daemon_up_spawn_wait_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-graph shared daemon lifecycle: 2 graphs on 1 daemon PID -> spawn -> wait -> detach."""
    daemon_home = tmp_path / "daemon_home"
    monkeypatch.setenv("SPAWNFLOW_DAEMON_HOME", str(daemon_home))

    worker_script = tmp_path / "agent_script.py"
    worker_script.write_text(
        """\
import os, subprocess, sys
subprocess.run(["spawnflow", "put", "findings/ok", f"done:{os.environ['SPAWNFLOW_AGENT_ID']}"], check=True)
subprocess.run(["spawnflow", "done"], check=True)
""",
        encoding="utf-8",
    )

    graph_a = tmp_path / "graph_a"
    graph_b = tmp_path / "graph_b"
    meta_a = start_daemon(graph_a, concurrency=2)
    meta_b = start_daemon(graph_b, concurrency=2)
    try:
        # Both graphs must share a single FastAPI daemon process with isolated graph routes.
        assert meta_a["pid"] == meta_b["pid"]
        assert meta_a["graph_id"] != meta_b["graph_id"]
        assert f"/graphs/{meta_a['graph_id']}" in meta_a["url"]
        assert f"/graphs/{meta_b['graph_id']}" in meta_b["url"]

        exports = format_exports(meta_a)
        assert "export SPAWNFLOW_URL=" in exports
        assert "export SPAWNFLOW_AGENT_ID=" in exports

        for name, meta in (("w_a", meta_a), ("w_b", meta_b)):
            env = {
                **os.environ,
                "SPAWNFLOW_URL": meta["url"],
                "SPAWNFLOW_AGENT_ID": meta["root_agent_id"],
                "SPAWNFLOW_CONTROLLER": meta["controller"],
                "SPAWNFLOW_GRAPH": meta["graph_dir"],
            }
            sp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "spawnflow.cli.main",
                    "spawn",
                    "--harness",
                    f"cmd:{sys.executable} {worker_script}",
                    "--name",
                    name,
                    "do work",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            assert name in sp.stdout

            wt = subprocess.run(
                [sys.executable, "-m", "spawnflow.cli.main", "wait", "--all", "--timeout", "10"],
                capture_output=True,
                text=True,
                env=env,
            )
            if wt.returncode != 0:
                log_file = daemon_home / "daemon.log"
                log_txt = (
                    log_file.read_text(encoding="utf-8", errors="replace")
                    if log_file.exists()
                    else ""
                )
                raise AssertionError(
                    f"wait failed ({wt.returncode}): {wt.stderr}\nDAEMON LOG:\n{log_txt}"
                )
            assert name in wt.stdout
            assert "DONE" in wt.stdout

        ga = Graph.open(graph_a, readonly=True)
        gb = Graph.open(graph_b, readonly=True)
        va = ga.get("findings/ok")
        vb = gb.get("findings/ok")
        assert va is not None and va.startswith("done:a_")
        assert vb is not None and vb.startswith("done:a_")
        assert va != vb
    finally:
        assert stop_daemon(graph_a) is True
        assert stop_daemon(graph_b) is True
        assert stop_daemon(graph_a) is False
