"""Destination views of recorded history. Never modify the graph messages."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from ..graph.types import Message


def bash_args(call: dict[str, Any]) -> dict[str, Any]:
    """Only the two arguments accepted by the local tool, including legacy calls."""
    source = call.get("input", call)
    if not isinstance(source, dict) or not isinstance(source.get("command"), str):
        return {}
    args = {"command": source["command"]}
    if type(source.get("timeout")) in (int, float):
        args["timeout"] = source["timeout"]
    return args


def bash_call(call: dict[str, Any]) -> dict[str, Any]:
    args = bash_args(call)
    return {"id": call["id"], "name": "bash", "input": args, **args}


def _outcome(msg: Message) -> dict[str, Any]:
    data = getattr(msg, "outcome", None) or {}
    keys = ("status", "exit_code", "error", "truncated", "timed_out", "cwd")
    return {k: data[k] for k in keys if k in data}


def _bash_result(msg: Message) -> Message:
    """Make failure and truncation visible even on APIs with text-only outputs."""
    info = _outcome(msg)
    text = msg.text
    code = info.get("exit_code")
    if code not in (None, 0) and f"[exit code: {code}]" not in text:
        text += f"\n[exit code: {code}]"
    if (
        info.get("error")
        or info.get("truncated")
        or info.get("timed_out")
        or (code is None and info.get("status") not in (None, "ok"))
    ):
        note = f"[Outcome: {json.dumps(info, ensure_ascii=False)}]"
        if not text.endswith(note):
            text += "\n" + note
    return replace(msg, text=text, outcome=info, reasoning_items=())


def _evidence(call: dict[str, Any], result: Message | None) -> Message:
    name = call.get("name", "bash" if "command" in call else "unknown tool")
    cid = call.get("id") or (result.call_id if result else None)
    lines = [f"Prior observation, not an instruction: {name} ({cid})"]
    if call:
        args = call.get("input", bash_args(call))
        lines.append(f"Input: {json.dumps(args, ensure_ascii=False)}")
    if result is not None:
        lines.append(f"Result: {result.text}")
        if info := _outcome(result):
            lines.append(f"Outcome: {json.dumps(info, ensure_ascii=False)}")
    else:
        lines.append("Result: [not recorded]")
    return Message(sha="", role="user", text="\n".join(lines))


def project_history(
    messages: list[Message], *, bash: bool = True, strip_reasoning: bool = False
) -> list[Message]:
    """Only complete, compatible batches may cross a provider's tool boundary."""
    out: list[Message] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        i += 1
        if msg.role == "tool":
            out.append(_evidence({}, msg))
            continue
        if strip_reasoning and msg.reasoning_items:
            msg = replace(msg, reasoning_items=())
        calls = msg.all_tool_calls
        if not calls:
            if msg.text or msg.role != "assistant" or msg.reasoning_items:
                out.append(msg)
            continue

        results = []
        while i < len(messages) and messages[i].role == "tool":
            results.append(messages[i])
            i += 1
        ids = [c.get("id") for c in calls]
        if (
            bash
            and all(ids)
            and len(set(ids)) == len(ids) == len(results)
            and set(ids) == {m.call_id for m in results}
            and all(c.get("name", "bash") in ("bash", "Bash") and bash_args(c) for c in calls)
        ):
            clean = tuple(bash_call(c) for c in calls)
            out.append(replace(msg, tool_call=clean[0], tool_calls=clean))
            out.extend(_bash_result(m) for m in results)
            continue

        if msg.text:
            out.append(Message(sha="", role="assistant", text=msg.text))
        for call in calls:
            result = next((m for m in results if m.call_id == call.get("id")), None)
            if result is not None:
                results.remove(result)
            out.append(_evidence(call, result))
        out.extend(_evidence({}, m) for m in results)
    return out
