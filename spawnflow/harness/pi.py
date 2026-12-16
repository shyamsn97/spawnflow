"""Pi --mode json: capture final message blocks and tool execution boundaries, not deltas."""

from __future__ import annotations

from ..graph.types import Usage
from .base import TurnContext
from .native import outcome, stream


def _parse_pi_line(line: str, ctx: TurnContext, state: dict) -> None:
    native = stream(ctx, state)
    ev = native.event(line)
    kind = ev.get("type")
    msg = ev.get("message") or {}
    if kind == "session" and ev.get("id"):
        state["session_id"] = str(ev["id"])
    elif kind == "message_end" and msg.get("role") == "assistant":
        blocks = [b for b in msg.get("content", []) if isinstance(b, dict)]
        tools = [b for b in blocks if b.get("type") == "toolCall"]
        if not tools or any(b.get("id") not in native.calls for b in tools):
            native.replies.extend(
                b["text"] for b in blocks if b.get("type") == "text" and b.get("text")
            )
            u = msg.get("usage") or {}
            state["usage"] = state.get("usage", Usage()) + Usage(
                input_tokens=int(u.get("input") or 0),
                output_tokens=int(u.get("output") or 0),
                cached_tokens=int(u.get("cacheRead") or 0),
                cost_usd=float((u.get("cost") or {}).get("total") or 0),
            )
        if msg.get("stopReason") in ("error", "aborted", "length"):
            native.gaps.append(f"incomplete Pi message: {msg['stopReason']}")
        for b in tools:
            native.start(b.get("id"), b.get("name"), b.get("arguments"))
    elif kind == "tool_execution_start":
        native.start(ev.get("toolCallId"), ev.get("toolName"), ev.get("args"))
    elif kind == "tool_execution_end" or (
        kind == "message_end" and msg.get("role") == "toolResult"
    ):
        result = ev.get("result") if kind == "tool_execution_end" else msg
        cid = ev.get("toolCallId") if kind == "tool_execution_end" else msg.get("toolCallId")
        if result is None:
            native.gaps.append(f"missing Pi tool output: {cid}")
            return
        data = result if isinstance(result, dict) else {"content": result}
        details = data.get("details")
        info = outcome({**(details if isinstance(details, dict) else {}), **data, **ev})
        if details is not None:
            info["details"] = details
            if isinstance(details, dict) and isinstance(details.get("truncation"), dict):
                info["truncated"] = bool(details["truncation"].get("truncated"))
        native.complete(cid, data.get("content", ""), info)
    elif kind == "agent_end":
        native.finished = True
    native.flush()
