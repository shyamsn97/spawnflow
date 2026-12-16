"""Headless Claude Code harness — thin preset over `ShellHarness.claude(...)`."""

from __future__ import annotations

from dataclasses import dataclass

from ..cli import CLAUDE_DELEGATION_TOOLS
from ..graph.types import Usage
from .base import TurnContext, TurnResult
from .native import outcome, stream


def _parse_claude_line(line: str, ctx: TurnContext, state: dict) -> None:
    native = stream(ctx, state)
    ev = native.event(line)
    if parent := ev.get("parent_tool_use_id"):
        native.gaps.append(f"native child outside Spawnflow: {parent}")
        return
    kind = ev.get("type")
    if kind in ("assistant", "user"):
        msg = ev.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), (list, str)):
            native.gaps.append(f"incomplete Claude {kind} message")
            return
        content = msg["content"]
        if isinstance(content, str):
            if kind == "assistant":
                native.replies.append(content)
            return
        blocks = [b for b in content if isinstance(b, dict)]
        if kind == "assistant":
            tools = [b for b in blocks if b.get("type") == "tool_use"]
            if not tools or any(b.get("id") not in native.calls for b in tools):
                native.replies.extend(
                    b["text"] for b in blocks if b.get("type") == "text" and b.get("text")
                )
            for b in tools:
                if b.get("name") in CLAUDE_DELEGATION_TOOLS:
                    native.gaps.append(f"native delegation outside Spawnflow: {b['name']}")
                    continue
                native.start(b.get("id"), b.get("name"), b.get("input"))
            for b in blocks:
                if b.get("type") not in ("tool_use", "text", "thinking", "redacted_thinking"):
                    native.gaps.append(f"unsupported Claude assistant block: {b.get('type')}")
        else:
            results = [b for b in blocks if b.get("type") == "tool_result"]
            details = ev.get("tool_use_result")
            if len(results) != 1 or not isinstance(details, dict):
                details = {}
            for b in results:
                cid = b.get("tool_use_id")
                if b.get("content") is None and not details:
                    native.gaps.append(f"missing tool result content: {cid}")
                    continue
                info = outcome({**details, **b})
                if details:
                    info["result"] = details
                native.complete(cid, b.get("content", details), info)
        native.flush()
    elif kind == "result" or ("result" in ev and "session_id" in ev):
        native.finished = True
        if ev.get("is_error"):
            native.gaps.append(f"Claude turn failed: {ev.get('subtype', 'error')}")
        if ev.get("result") is not None:
            state["text"] = str(ev["result"])
        raw_u = ev.get("usage") or {}
        prev_sid = ctx.meta.get("claude_session_id")
        new_sid = str(ev["session_id"]) if ev.get("session_id") else prev_sid
        prev_cost = float(ctx.meta.get("claude_session_cost_usd") or 0.0)
        total_cost = float(ev.get("total_cost_usd") or 0.0)
        delta_cost = (
            max(0.0, total_cost - prev_cost) if (new_sid and new_sid == prev_sid) else total_cost
        )
        if new_sid:
            state["session_id"] = new_sid
            state["session_meta"] = {"claude_session_cost_usd": total_cost}
        state["usage"] = Usage(
            input_tokens=int(raw_u.get("input_tokens") or 0),
            output_tokens=int(raw_u.get("output_tokens") or 0),
            cached_tokens=int(raw_u.get("cache_read_input_tokens") or 0),
            cost_usd=delta_cost,
        )


@dataclass
class ClaudeCodeHarness:
    """Drive an agent with headless Claude Code (`claude -p --output-format stream-json`)."""

    model: str | None = None
    permission_mode: str = "bypassPermissions"
    max_budget_usd: float | None = None
    extra_args: tuple[str, ...] = ()
    timeout: float = 600.0
    executable: str = "claude"

    async def step(self, ctx: TurnContext) -> TurnResult:
        from .shell import ShellHarness

        return await ShellHarness.claude(
            model=self.model,
            permission_mode=self.permission_mode,
            max_budget_usd=self.max_budget_usd,
            extra_args=self.extra_args,
            timeout=self.timeout,
            executable=self.executable,
        ).step(ctx)
