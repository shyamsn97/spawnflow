"""Tests for the read-only `spawnflow graph <dir> <subcmd>` CLI and standalone shim."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from spawnflow.cli.main import main as cli_main
from spawnflow.graph import Graph, NodeState, Usage
from spawnflow.graph.types import _store_message
from spawnflow.harness.bash import ensure_cli_shim


def _run_cli(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> tuple[int, str, str]:
    code = 0
    try:
        cli_main(argv)
    except SystemExit as exc:
        code = int(exc.code) if exc.code is not None else 0
    out = capsys.readouterr()
    return code, out.out, out.err


def _build_rich_graph(tmp_path: Path) -> dict[str, Any]:
    gdir = tmp_path / "run_graph"
    wd0 = tmp_path / "wd_peer0"
    wd1 = tmp_path / "wd_peer1"
    wd0.mkdir()
    wd1.mkdir()

    (wd0 / "solution.py").write_text("x = 1\nprint('v1')\n", encoding="utf-8")
    (wd0 / "notes.txt").write_text("initial notes\n", encoding="utf-8")
    (wd0 / "blob.bin").write_bytes(b"\x00\x01\x02\xff")

    g = Graph.open(gdir)
    p0 = g.spawn(
        "peer",
        "Solve the optimization problem.",
        name="peer_0",
        workdir=wd0,
        snapshot_workdir=True,
    )
    spawn_sha = p0.head.sha

    # Step 1: assistant runs a bash command, updates solution.py, has reasoning_items
    (wd0 / "solution.py").write_text("x = 2\nprint('hex lattice')\n", encoding="utf-8")
    (wd0 / "extra.py").write_text("VALUE = 42\n", encoding="utf-8")
    a1 = _store_message(
        g.store,
        "assistant",
        "Trying hex lattice warm-start.",
        tool_calls=[{"id": "tc_1", "command": "python3 solution.py && echo SECRET_COMPACT_TOKEN"}],
        reasoning_items=[{"type": "reasoning", "summary": "internal chain of thought"}],
        usage=Usage(input_tokens=1000, output_tokens=200, cached_tokens=300, cost_usd=0.015),
    )
    t1 = _store_message(
        g.store,
        "tool",
        "hex lattice\nSECRET_COMPACT_TOKEN\n",
        call_id="tc_1",
    )
    step1 = p0.commit_step(
        [a1, t1],
        base_msg_count=len(p0.head.message_shas),
        usage=Usage(input_tokens=1000, output_tokens=200, cached_tokens=300, cost_usd=0.015),
        tree_sha=g.store.snapshot_dir(wd0),
        event_data={"tool_calls": ["python3 solution.py"]},
    )

    # Step 2: update solution.py + binary file, mark IDLE
    (wd0 / "solution.py").write_text("x = 3\nprint('hex lattice + polish')\n", encoding="utf-8")
    (wd0 / "blob.bin").write_bytes(b"\x00\x01\x02\xfe\xaa")
    a2 = _store_message(
        g.store,
        "assistant",
        "",
        tool_calls=[{"id": "tc_2", "command": "spawnflow idle"}],
        usage=Usage(input_tokens=800, output_tokens=100, cost_usd=0.008),
    )
    t2 = _store_message(g.store, "tool", "IDLE\n", call_id="tc_2")
    step2 = p0.commit_step(
        [a2, t2],
        base_msg_count=len(p0.head.message_shas),
        wants_idle=True,
        usage=Usage(input_tokens=800, output_tokens=100, cost_usd=0.008),
        tree_sha=g.store.snapshot_dir(wd0),
        event_data={"tool_calls": ["spawnflow idle"]},
    )

    # Add a few more messages so compact() actually drops step1's messages
    for i in range(4):
        p0.inject(f"follow-up note {i}", reason="inject", state=NodeState.RUNNING)
    pre_compact_sha = p0.head.sha
    p0.compact("Summary of earlier exploration", keep_head=1, keep_tail=2)
    p0.set_idle(reason="done_check")

    # Fork a child from step1
    forked = p0.fork(at=step1.sha, name="peer_0_fork", workdir=wd1, task="Try annealing branch")
    (wd1 / "solution.py").write_text("x = 99\nprint('annealing')\n", encoding="utf-8")
    fork_step = forked.record("echo annealing", "annealing\n", snapshot_workdir=True)
    forked.set_done(reason="finished")

    # Another top-level peer sharing unchanged file content for dedup testing
    wd2 = tmp_path / "wd_peer2"
    wd2.mkdir()
    (wd2 / "extra.py").write_text("VALUE = 42\n", encoding="utf-8")
    p2 = g.spawn(
        "peer",
        "Check baseline.",
        name="peer_2",
        workdir=wd2,
        snapshot_workdir=True,
    )
    p2.set_idle()

    # KV writes (host + agent authored)
    g.put("evals/e001", json.dumps({"agent": "peer_0", "score": 0.51, "evals_remaining": 0}))
    g.put("forum/peer_0-win", "line one win\nline two detail", author=p0.id)
    g.put("forum/long", "A" * 200, author=forked.id)

    # Extra usage (simulating llm_query host tool)
    g.add_usage(Usage(input_tokens=500, output_tokens=150, cost_usd=0.004))

    return {
        "dir": gdir,
        "p0": p0,
        "forked": forked,
        "p2": p2,
        "spawn_sha": spawn_sha,
        "step1_sha": step1.sha,
        "step2_sha": step2.sha,
        "pre_compact_sha": pre_compact_sha,
        "fork_step_sha": fork_step.sha,
    }


def test_tree_agents_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = str(fx["dir"])

    code, out, _ = _run_cli(capsys, ["graph", gdir, "tree"])
    assert code == 0
    assert "peer_0" in out and "peer_0_fork" in out and "peer_2" in out

    code, out, _ = _run_cli(capsys, ["graph", gdir, "tree", "--json"])
    assert code == 0
    tree_data = json.loads(out)
    assert len(tree_data) == 2
    p0_node = next(n for n in tree_data if n["name"] == "peer_0")
    assert len(p0_node["children"]) == 1
    assert p0_node["children"][0]["name"] == "peer_0_fork"

    # agents filtering (case-insensitive state, --top)
    code, out, _ = _run_cli(capsys, ["graph", gdir, "agents", "--state", "done", "--json"])
    assert code == 0
    done_agents = json.loads(out)
    assert [a["name"] for a in done_agents] == ["peer_0_fork"]

    code, out, _ = _run_cli(capsys, ["graph", gdir, "agents", "--top"])
    assert code == 0
    lines = out.strip().splitlines()
    assert len(lines) == 2

    # usage: graph total breaks out extra usage; single agent works by name
    code, out, _ = _run_cli(capsys, ["graph", gdir, "usage"])
    assert code == 0
    assert "total:" in out and "agents:" in out and "extra:" in out

    code, out, _ = _run_cli(capsys, ["graph", gdir, "usage", "--json"])
    assert code == 0
    u_json = json.loads(out)
    assert u_json["extra"]["total_tokens"] == 650
    assert u_json["total"]["total_tokens"] == u_json["agents"]["total_tokens"] + 650

    code, out, _ = _run_cli(capsys, ["graph", gdir, "usage", "peer_0", "--json"])
    assert code == 0
    assert json.loads(out)["total_tokens"] == 2100


def test_kv_and_get(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = str(fx["dir"])

    code, out, _ = _run_cli(capsys, ["graph", gdir, "kv", "forum/"])
    assert code == 0
    lines = out.strip().splitlines()
    assert len(lines) == 2
    # author IDs resolved to agent names
    assert "forum/peer_0-win\tpeer_0\tline one win" in lines[0]
    assert "line two detail" not in lines[0]
    assert lines[1].startswith("forum/long\tpeer_0_fork\t")
    assert lines[1].endswith("...")

    code, out, _ = _run_cli(capsys, ["graph", gdir, "kv", "forum/", "--full"])
    assert code == 0
    assert "line two detail" in out
    assert "A" * 200 in out

    code, out, _ = _run_cli(capsys, ["graph", gdir, "kv", "evals/", "--json"])
    assert code == 0
    recs = json.loads(out)
    assert recs[0]["author"] is None
    assert recs[0]["author_name"] == "host"

    code, out, _ = _run_cli(capsys, ["graph", gdir, "get", "forum/peer_0-win"])
    assert code == 0
    assert out == "line one win\nline two detail\n"

    code, _, err = _run_cli(capsys, ["graph", gdir, "get", "does/not/exist"])
    assert code == 1
    assert "key not found" in err


def test_history_messages_and_events(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = str(fx["dir"])

    # Forked agent history marks ancestor nodes belonging to parent
    code, out, _ = _run_cli(capsys, ["graph", gdir, "history", "peer_0_fork"])
    assert code == 0
    assert "spawn (peer_0)" in out
    assert "fork" in out

    code, out, _ = _run_cli(capsys, ["graph", gdir, "history", "peer_0", "--last", "2", "--json"])
    assert code == 0
    h_json = json.loads(out)
    assert len(h_json) == 2
    assert h_json[-1]["op"] == "idle"

    # Messages: compact view, original index preserved under --role, --at prefix & head~N
    code, out, _ = _run_cli(
        capsys,
        ["graph", gdir, "messages", "peer_0", "--at", fx["step2_sha"][:8], "--role", "assistant"],
    )
    assert code == 0
    lines = out.strip().splitlines()
    assert lines[0].startswith("[1] assistant")
    assert "[bash: python3 solution.py" in lines[0]
    assert lines[1].startswith("[3] assistant")
    assert "[bash: spawnflow idle]" in lines[1]

    # Pre-compaction --at finds SECRET_COMPACT_TOKEN; --full hides reasoning unless --reasoning
    code, out, _ = _run_cli(
        capsys,
        [
            "graph",
            gdir,
            "messages",
            "peer_0",
            "--at",
            fx["pre_compact_sha"][:8],
            "--range",
            "1:3",
            "--full",
        ],
    )
    assert code == 0
    assert "SECRET_COMPACT_TOKEN" in out
    assert "internal chain of thought" not in out

    code, out, _ = _run_cli(
        capsys,
        [
            "graph",
            gdir,
            "messages",
            "peer_0",
            "--at",
            fx["step1_sha"][:8],
            "--range",
            "1",
            "--full",
            "--reasoning",
        ],
    )
    assert code == 0
    assert "internal chain of thought" in out

    # head~1 walking works
    code, out, _ = _run_cli(
        capsys, ["graph", gdir, "messages", "peer_0", "--at", "head~1", "--json"]
    )
    assert code == 0
    assert len(json.loads(out)) > 0

    # events filtering by agent name & kind
    code, out, _ = _run_cli(capsys, ["graph", gdir, "events", "--agent", "peer_0", "--kind", "put"])
    assert code == 0
    assert "forum/peer_0-win" in out and "\tpeer_0\t" in out


def test_files_file_and_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = str(fx["dir"])

    # files at spawn_sha should NOT contain extra.py (even though extra.py exists on disk now!)
    code, out, _ = _run_cli(
        capsys, ["graph", gdir, "files", "peer_0", "--at", fx["spawn_sha"][:8], "-l"]
    )
    assert code == 0
    assert "solution.py" in out
    assert "extra.py" not in out

    code, _, err = _run_cli(
        capsys, ["graph", gdir, "file", "peer_0", "extra.py", "--at", fx["spawn_sha"][:8]]
    )
    assert code == 1
    assert "not found in snapshot" in err

    # Binary file via --json uses base64
    code, out, _ = _run_cli(capsys, ["graph", gdir, "file", "peer_0", "blob.bin", "--json"])
    assert code == 0
    f_json = json.loads(out)
    assert f_json["encoding"] == "base64"
    assert base64.b64decode(f_json["content"]) == b"\x00\x01\x02\xfe\xaa"

    # diff with NO shas defaults to root..head
    code, out, _ = _run_cli(capsys, ["graph", gdir, "diff", "peer_0", "--stat"])
    assert code == 0
    assert "solution.py\t+2 -2" in out
    assert "extra.py\t+1 -0" in out
    assert "blob.bin\tBin" in out

    # diff with `-- <path>` and no SHAs
    code, out, _ = _run_cli(capsys, ["graph", gdir, "diff", "peer_0", "--", "solution.py"])
    assert code == 0
    assert "--- a/solution.py" in out
    assert "+print('hex lattice + polish')" in out
    assert "extra.py" not in out
    assert "Binary files" not in out

    # diff between explicit SHA prefixes with `-- <path>`
    code, out, _ = _run_cli(
        capsys,
        [
            "graph",
            gdir,
            "diff",
            "peer_0",
            fx["spawn_sha"][:8],
            fx["step1_sha"][:8],
            "--",
            "solution.py",
        ],
    )
    assert code == 0
    assert "+print('hex lattice')" in out

    # diff on forked agent defaults to its fork node..head (only its own change)
    code, out, _ = _run_cli(capsys, ["graph", gdir, "diff", "peer_0_fork", "--stat"])
    assert code == 0
    assert "solution.py" in out
    assert "extra.py" not in out


def test_file_no_snapshot_strict_at_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gdir = tmp_path / "nosnap"
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "a.txt").write_text("hello\n", encoding="utf-8")

    g = Graph.open(gdir)
    a = g.spawn("worker", "task", name="w0", workdir=wd, snapshot_workdir=False)
    first_sha = a.head.sha
    a.inject("step 2")

    # Head falls back to existing workdir
    code, out, _ = _run_cli(capsys, ["graph", str(gdir), "files", "w0"])
    assert code == 0
    assert "a.txt" in out

    # Explicit historical --at refuses to leak current disk
    code, _, err = _run_cli(capsys, ["graph", str(gdir), "files", "w0", "--at", first_sha[:8]])
    assert code == 1
    assert "no workspace snapshot recorded" in err


def test_grep_sources_flags_dedup_and_all_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = str(fx["dir"])

    # Fixed-string match on JSON fragment in KV
    code, out, _ = _run_cli(
        capsys, ["graph", gdir, "grep", "-F", '"evals_remaining": 0', "--in", "kv"]
    )
    assert code == 0
    assert "kv:evals/e001:" in out

    # Compacted message NOT found in head-only grep, FOUND with --all-history
    code, _, _ = _run_cli(
        capsys,
        ["graph", gdir, "grep", "SECRET_COMPACT_TOKEN", "--agent", "peer_0", "--in", "messages"],
    )
    assert code == 1

    code, out, _ = _run_cli(
        capsys,
        [
            "graph",
            gdir,
            "grep",
            "SECRET_COMPACT_TOKEN",
            "--agent",
            "peer_0",
            "--in",
            "messages",
            "--all-history",
        ],
    )
    assert code == 0
    assert "peer_0:msg[" in out

    # File deduplication: extra.py ("VALUE = 42") exists identically in peer_0, peer_0_fork, peer_2
    code, out, _ = _run_cli(capsys, ["graph", gdir, "grep", "VALUE = 42", "--in", "files"])
    assert code == 0
    assert len(out.strip().splitlines()) == 1

    # --max caps output and writes truncation notice to stderr
    code, out, err = _run_cli(capsys, ["graph", gdir, "grep", "-i", "e", "--max", "2"])
    assert code == 0
    assert len(out.strip().splitlines()) == 2
    assert "more matches omitted" in err

    # Pattern starting with '-' after `--` works
    code, _, _ = _run_cli(capsys, ["graph", gdir, "grep", "-F", "--", "-not-present-xyz"])
    assert code == 1


def test_readonly_enforcement(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _build_rich_graph(tmp_path)
    gdir = fx["dir"]

    # Make the entire graph directory tree read-only
    all_paths = [gdir, *gdir.rglob("*")]
    for p in reversed(all_paths):
        p.chmod(0o555 if p.is_dir() else 0o444)
    try:
        for subcmd in (
            ["tree"],
            ["agents"],
            ["usage"],
            ["kv"],
            ["history", "peer_0"],
            ["messages", "peer_0", "--last", "2"],
            ["events"],
            ["files", "peer_0"],
            ["diff", "peer_0", "--stat"],
            ["grep", "hex"],
        ):
            code, _, err = _run_cli(capsys, ["graph", str(gdir), *subcmd])
            assert code == 0, f"subcmd {subcmd} failed on read-only dir: {err}"
    finally:
        for p in all_paths:
            p.chmod(0o755 if p.is_dir() else 0o644)


def test_standalone_shim_runs_without_spawnflow_installed(tmp_path: Path) -> None:
    fx = _build_rich_graph(tmp_path)
    bin_dir = ensure_cli_shim(tmp_path / "isolated_bin")
    shim = bin_dir / "spawnflow"
    assert shim.exists()
    assert (bin_dir / "_spawnflow" / "spawnflow" / "cli" / "graph.py").exists()

    # Run with `-I -S` (isolated + no site-packages -> pure stdlib, `spawnflow` not on sys.path)
    env = {"PATH": os.environ.get("PATH", "")}
    proc = subprocess.run(
        [sys.executable, "-I", "-S", str(shim), "graph", str(fx["dir"]), "tree", "--json"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert len(data) == 2

    proc_diff = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(shim),
            "graph",
            str(fx["dir"]),
            "diff",
            "peer_0",
            "--stat",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_diff.returncode == 0, proc_diff.stderr
    assert "solution.py" in proc_diff.stdout
