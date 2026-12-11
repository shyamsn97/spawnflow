"""Uniform `Harness` protocol, `TurnContext`, `TurnResult`, and subprocess helpers.

Harnesses never import `Graph` or `Flow`. Every harness — built-in `BashHarness`,
`ClaudeCodeHarness`, `CodexHarness`, `ACPHarness`, or custom — receives a `TurnContext`
and reports tool calls / intermediate `Node`s / metadata back to the `Server`.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..graph.types import Message, Usage

EXTERNAL_PREAMBLE = """\
You are running as agent `{name}` (`{agent_id}`) inside a `spawnflow` multi-agent graph.
You can coordinate with the graph from your shell using the `spawnflow` CLI (already on PATH):
- `spawnflow spawn [--fork] [--key K] [--profile P] <task>` — spawn or zero-copy fork a child agent
- `spawnflow status` — list all agents and states
- `spawnflow send <id|name> <msg>` — wake/message another agent
- `spawnflow put <key> [--if-absent] <val>` / `spawnflow get <key>` / `spawnflow list [prefix]` — shared KV
- `spawnflow watch <prefix> [--match STR]` — opt-in wake on KV writes
- `spawnflow exec [--no-snapshot] <cmd>` — run a bash command locally and record it as a graph Node
- `spawnflow call llm_query -` — fast one-shot sub-LLM call (JSON on stdin)
- `spawnflow done` — mark yourself DONE permanently when your task is finished (otherwise you pause in IDLE waiting for messages)
"""


@dataclass
class TurnContext:
    """Everything a `Harness` needs to execute one turn without touching `Graph` directly."""

    agent_id: str
    name: str
    profile: str
    workdir: Path
    system: str
    env: dict[str, str]
    bin_dir: Path
    messages: list[Message]
    meta: dict[str, Any] = field(default_factory=dict)
    parent_meta: dict[str, Any] = field(default_factory=dict)
    meter: str = ""
    emit_tool_start: Callable[[str], None] = field(default=lambda _cmd: None)
    record_node: Callable[[str, str, str], None] = field(default=lambda _c, _o, _a="": None)
    set_meta: Callable[..., None] = field(default=lambda **_kw: None)
    strip_reasoning: Callable[[], list[Message]] = field(default=lambda: [])


@dataclass(frozen=True)
class TurnResult:
    """Output of one harness turn (`Harness.step`), committed atomically by the `Server`."""

    text: str = ""
    usage: Usage = field(default_factory=Usage)
    messages: tuple[dict[str, Any], ...] = ()
    wants_idle: bool = True
    idle_reason: str = "turn_done"
    event_data: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Harness(Protocol):
    """One-method protocol for running an agent turn on any `Worker`."""

    async def step(self, ctx: TurnContext) -> TurnResult: ...


_BASH_DEFAULT_PREFIX = "You are an autonomous coding agent with a single tool: `bash`."
_BASH_DEFAULT_TAIL = "writing brittle keyword heuristics."


def _new_user_prompt(ctx: TurnContext, *, is_first: bool) -> str:
    """Collect user messages since the last assistant message (or full initial task + preamble)."""
    msgs = ctx.messages
    last_asst = -1
    for i, m in enumerate(msgs):
        if m.role == "assistant":
            last_asst = i
    pending = [m.text for m in msgs[last_asst + 1 :] if m.role == "user" and m.text.strip()]
    body = "\n\n".join(pending) if pending else "Continue your task."
    if not is_first:
        return body
    sys_text = (ctx.system or "").strip()
    if not sys_text or sys_text.startswith(_BASH_DEFAULT_PREFIX):
        preamble = EXTERNAL_PREAMBLE.format(name=ctx.name, agent_id=ctx.agent_id).rstrip()
        extra = ""
        if _BASH_DEFAULT_TAIL in sys_text:
            after = sys_text.split(_BASH_DEFAULT_TAIL, 1)[1].strip()
            if after:
                extra = "\n\n" + after
        elif "<available_skills>" in sys_text:
            extra = "\n\n" + sys_text[sys_text.index("<available_skills>") :].strip()
        return f"{preamble}{extra}\n\nTask:\n{body}"
    return f"{sys_text}\n\nTask:\n{body}"


def _build_env(
    env: dict[str, str], bin_dir: Path, extra: dict[str, str] | None = None
) -> dict[str, str]:
    merged = dict(os.environ)
    merged.update(env)
    if extra:
        merged.update(extra)
    cur_path = merged.get("PATH", "")
    merged["PATH"] = f"{bin_dir}:{cur_path}" if cur_path else str(bin_dir)
    return merged


async def _run_cli(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> tuple[str, str, int]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        return "", f"timed out after {timeout:.0f}s", 124
    return (
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
        proc.returncode or 0,
    )


async def _stream_cli(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    on_line: Callable[[str], None],
) -> tuple[str, str, int]:
    """Run a CLI subprocess, streaming stdout lines live to `on_line` while collecting stdout/stderr."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=16 * 1024 * 1024,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_lines: list[str] = []

    async def _read_stdout() -> None:
        assert proc.stdout is not None
        buf = bytearray()
        while True:
            chunk = await proc.stdout.read(65536)
            if not chunk:
                if buf:
                    line = buf.decode("utf-8", errors="replace").rstrip("\r\n")
                    out_lines.append(line)
                    on_line(line)
                break
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).decode("utf-8", errors="replace").rstrip("\r")
                del buf[: nl + 1]
                out_lines.append(line)
                on_line(line)

    async def _read_stderr() -> str:
        assert proc.stderr is not None
        return (await proc.stderr.read()).decode("utf-8", errors="replace")

    try:
        _, stderr_text = await asyncio.wait_for(
            asyncio.gather(_read_stdout(), _read_stderr()),
            timeout=timeout,
        )
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return "\n".join(out_lines), f"timed out after {timeout:.0f}s", 124

    return "\n".join(out_lines), stderr_text, proc.returncode or 0
