"""Headless Codex CLI harness (`codex exec --json` / `resume` / `fork`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..graph.types import Usage
from .base import TurnContext, TurnResult, _build_env, _new_user_prompt, _stream_cli


def _codex_item_cmd(item: dict[str, Any]) -> str | None:
    itype = item.get("type")
    if itype == "command_execution":
        return str(item.get("command") or "bash")
    if itype == "file_change":
        changes = item.get("changes") or []
        paths = [str(c.get("path", "")) for c in changes if isinstance(c, dict)]
        return f"file_change({', '.join(paths[:5])})" if paths else "file_change"
    if itype == "mcp_tool_call":
        return f"mcp:{item.get('server', '')}.{item.get('tool', '')}"
    return None


@dataclass
class CodexHarness:
    """Drive an agent with Codex CLI, streaming tool calls into graph `Node`s."""

    model: str | None = None
    bypass_sandbox: bool = True
    extra_args: tuple[str, ...] = ()
    timeout: float = 600.0
    executable: str = "codex"

    async def step(self, ctx: TurnContext) -> TurnResult:
        tid = ctx.meta.get("codex_thread_id")
        fork_from_tid: str | None = None
        if not tid and ctx.parent_meta:
            fork_from_tid = ctx.parent_meta.get("codex_thread_id")

        prompt = _new_user_prompt(ctx, is_first=(tid is None and fork_from_tid is None))

        if tid:
            argv = [self.executable, "exec", "resume", str(tid), "--json"]
        elif fork_from_tid:
            argv = [self.executable, "exec", "fork", str(fork_from_tid), "--json"]
        else:
            argv = [self.executable, "exec", "--json"]
        argv.append("--skip-git-repo-check")
        if self.bypass_sandbox:
            argv.append("--dangerously-bypass-approvals-and-sandbox")
        if self.model:
            argv.extend(["-m", self.model])
        argv.extend(self.extra_args)
        argv.append(prompt)

        replies: list[str] = []
        usage = Usage()

        def _on_line(line: str) -> None:
            nonlocal usage
            s = line.strip()
            if not s or not s.startswith("{"):
                return
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                return
            if not isinstance(ev, dict):
                return
            etype = ev.get("type")
            if etype == "thread.started" and ev.get("thread_id"):
                ctx.set_meta(codex_thread_id=str(ev["thread_id"]))
            elif etype == "item.started":
                item = ev.get("item") or {}
                if isinstance(item, dict) and (cmd := _codex_item_cmd(item)):
                    ctx.emit_tool_start(cmd)
            elif etype == "item.completed":
                item = ev.get("item") or {}
                if not isinstance(item, dict):
                    return
                itype = item.get("type")
                if itype == "agent_message" and item.get("text"):
                    replies.append(str(item["text"]))
                elif (cmd := _codex_item_cmd(item)) is not None:
                    out = str(
                        item.get("aggregated_output")
                        or item.get("output")
                        or item.get("result")
                        or item.get("status")
                        or ""
                    )
                    if item.get("exit_code") not in (None, 0):
                        out = f"{out}\n[exit code: {item['exit_code']}]".lstrip()
                    ctx.record_node(cmd, out, "")
            elif etype == "turn.completed":
                u = ev.get("usage") or {}
                usage = usage + Usage(
                    input_tokens=int(u.get("input_tokens") or 0),
                    output_tokens=int(u.get("output_tokens") or 0),
                    cached_tokens=int(u.get("cached_input_tokens") or 0),
                )

        stdout, stderr, code = await _stream_cli(
            argv,
            cwd=ctx.workdir,
            env=_build_env(ctx.env, ctx.bin_dir),
            timeout=self.timeout,
            on_line=_on_line,
        )

        text = "\n".join(replies).strip() or (
            f"[codex exit {code}]: {stderr.strip()}" if code != 0 else stdout.strip()
        )
        return TurnResult(
            text=text,
            usage=usage,
            wants_idle=True,
            idle_reason="turn_done",
            event_data={"text": text[:200], "usage": usage.as_dict()},
        )
