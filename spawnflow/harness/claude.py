"""Headless Claude Code harness (`claude -p --output-format stream-json --verbose`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..graph.types import Usage
from .base import TurnContext, TurnResult, _build_env, _new_user_prompt, _stream_cli


def _format_claude_tool_cmd(name: str, inp: Any) -> str:
    if name == "Bash" and isinstance(inp, dict) and inp.get("command"):
        return str(inp["command"])
    if isinstance(inp, dict):
        brief = json.dumps(inp, ensure_ascii=False)
        return f"{name}({brief[:300]})"
    return f"{name}({str(inp)[:300]})"


def _extract_tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text") or ""))
            else:
                parts.append(str(blk))
        return "\n".join(parts)
    return str(content) if content is not None else ""


@dataclass
class ClaudeCodeHarness:
    """Drive an agent with headless Claude Code, streaming tool calls into graph `Node`s."""

    model: str | None = None
    permission_mode: str = "bypassPermissions"
    max_budget_usd: float | None = None
    extra_args: tuple[str, ...] = ()
    timeout: float = 600.0
    executable: str = "claude"

    async def step(self, ctx: TurnContext) -> TurnResult:
        prev_sid = ctx.meta.get("claude_session_id")
        prev_cost = float(ctx.meta.get("claude_session_cost_usd") or 0.0)
        fork_from_sid: str | None = None
        if not prev_sid and ctx.parent_meta:
            fork_from_sid = ctx.parent_meta.get("claude_session_id")

        prompt = _new_user_prompt(ctx, is_first=(prev_sid is None and fork_from_sid is None))
        argv = [self.executable, "-p", prompt, "--output-format", "stream-json", "--verbose"]
        if self.model:
            argv.extend(["--model", self.model])
        if self.permission_mode == "bypassPermissions":
            argv.append("--dangerously-skip-permissions")
        elif self.permission_mode:
            argv.extend(["--permission-mode", self.permission_mode])
        if self.max_budget_usd is not None:
            argv.extend(["--max-budget-usd", f"{self.max_budget_usd:.4f}"])
        if prev_sid:
            argv.extend(["--resume", str(prev_sid)])
        elif fork_from_sid:
            argv.extend(["--resume", str(fork_from_sid), "--fork-session"])
        argv.extend(self.extra_args)

        pending_tools: dict[str, tuple[str, str]] = {}
        result_data: dict[str, Any] | None = None

        def _on_line(line: str) -> None:
            nonlocal result_data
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
            if etype == "assistant":
                msg = ev.get("message") or {}
                blocks = msg.get("content") or []
                asst_texts: list[str] = []
                for blk in blocks:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text" and blk.get("text"):
                        asst_texts.append(str(blk["text"]))
                    elif btype == "tool_use":
                        tid = str(blk.get("id") or "")
                        cmd = _format_claude_tool_cmd(
                            str(blk.get("name") or "tool"), blk.get("input")
                        )
                        pending_tools[tid] = (cmd, "\n".join(asst_texts))
                        asst_texts.clear()
                        ctx.emit_tool_start(cmd)
            elif etype == "user":
                msg = ev.get("message") or {}
                blocks = msg.get("content") or []
                for blk in blocks:
                    if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                        continue
                    tid = str(blk.get("tool_use_id") or "")
                    cmd, asst = pending_tools.pop(tid, ("tool", ""))
                    out = _extract_tool_result_text(blk.get("content"))
                    ctx.record_node(cmd, out, asst)
            elif etype == "result" or ("result" in ev and "session_id" in ev):
                result_data = ev

        stdout, stderr, code = await _stream_cli(
            argv,
            cwd=ctx.workdir,
            env=_build_env(ctx.env, ctx.bin_dir),
            timeout=self.timeout,
            on_line=_on_line,
        )

        text = stdout.strip() or stderr.strip()
        usage = Usage()
        if result_data is not None:
            new_sid = str(result_data["session_id"]) if result_data.get("session_id") else prev_sid
            cum_cost = float(result_data.get("total_cost_usd") or 0.0)
            delta_cost = (
                max(0.0, cum_cost - prev_cost) if (new_sid and new_sid == prev_sid) else cum_cost
            )
            if new_sid:
                ctx.set_meta(claude_session_id=new_sid, claude_session_cost_usd=cum_cost)
            text = str(result_data.get("result") or text)
            u = result_data.get("usage") or {}
            usage = Usage(
                input_tokens=int(u.get("input_tokens") or 0),
                output_tokens=int(u.get("output_tokens") or 0),
                cached_tokens=int(u.get("cache_read_input_tokens") or 0),
                cost_usd=delta_cost,
            )
        elif code != 0 and stderr:
            text = f"[claude exit {code}]: {stderr.strip()}"

        return TurnResult(
            text=text,
            usage=usage,
            wants_idle=True,
            idle_reason="turn_done",
            event_data={"text": text[:200], "usage": usage.as_dict()},
        )
