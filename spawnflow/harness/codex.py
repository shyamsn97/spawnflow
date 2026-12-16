"""Headless Codex CLI harness — thin preset over `ShellHarness.codex(...)`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..graph.types import Usage
from .base import TurnContext, TurnResult
from .native import NativeStream, outcome, stream

if TYPE_CHECKING:
    from .shell import ShellHarness


def _tool_item(native: NativeStream, item: dict, completed: bool) -> None:
    kind = item.get("type")
    cid = item.get("id")
    previous = native.calls.get(cid, {})
    name = kind
    args = previous.get("input")
    info = outcome(item)
    output = item.get("aggregated_output", item.get("output", item.get("result")))
    if kind == "command_execution":
        name = "bash"
        if "command" in item:
            args = {"command": item["command"]}
    elif kind == "file_change":
        # Codex exposes effects, not the original edit arguments.
        args = {}
        if "changes" in item:
            info["changes"] = item["changes"]
            if output is None:
                output = item["changes"]
    elif kind in ("mcp_tool_call", "dynamic_tool_call"):
        name = item.get("tool", previous.get("name"))
        args = item.get("arguments", args)
        if item.get("server"):
            info["server"] = item["server"]
        if isinstance(output, dict):
            info["result"] = output
            if output.get("isError"):
                info["status"] = "error"
    elif kind == "web_search":
        args = {k: item[k] for k in ("query", "action") if k in item} or args
    elif kind in ("reasoning", "agent_message", "todo_list"):
        return
    else:
        native.gaps.append(f"unsupported Codex item: {kind}")
        return

    native.start(cid, name, args)
    if completed:
        if output is None and not item.get("error"):
            native.gaps.append(f"missing Codex tool output: {cid}")
            return
        native.complete(cid, output if output is not None else item.get("error"), info)
        native.flush()


def _parse_codex_line(line: str, ctx: TurnContext, state: dict) -> None:
    native = stream(ctx, state)
    ev = native.event(line)
    kind = ev.get("type")
    if kind == "thread.started" and ev.get("thread_id"):
        state["session_id"] = str(ev["thread_id"])
    elif kind in ("item.started", "item.completed"):
        item = ev.get("item")
        if not isinstance(item, dict):
            native.gaps.append("missing Codex item")
        elif item.get("type") == "agent_message" and kind == "item.completed":
            text = str(item.get("text") or "")
            if mid := item.get("id"):
                seen = state.setdefault("message_ids", {})
                if mid in seen:
                    if seen[mid] != text:
                        raise ValueError(f"conflicting Codex message: {mid}")
                    return
                seen[mid] = text
            if text:
                native.replies.append(text)
        else:
            _tool_item(native, item, kind == "item.completed")
    elif kind == "turn.completed":
        native.finished = True
        u = ev.get("usage") or {}
        state["usage"] = state.get("usage", Usage()) + Usage(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            cached_tokens=int(u.get("cached_input_tokens") or 0),
        )
    elif kind in ("turn.failed", "error"):
        native.gaps.append(f"Codex {kind}")


@dataclass
class CodexHarness:
    """Drive an agent with Codex CLI (`codex exec --json` / `resume`)."""

    model: str | None = None
    bypass_sandbox: bool = True
    extra_args: tuple[str, ...] = ()
    timeout: float = 600.0
    executable: str = "codex"

    def _to_shell(self) -> ShellHarness:
        from .shell import ShellHarness

        return ShellHarness.codex(
            model=self.model,
            executable=self.executable,
            bypass_sandbox=self.bypass_sandbox,
            extra_args=self.extra_args,
            timeout=self.timeout,
        )

    async def step(self, ctx: TurnContext) -> TurnResult:
        return await self._to_shell().step(ctx)
