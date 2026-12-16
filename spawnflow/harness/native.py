"""Per-turn correlation for managed JSON streams. No provider sessions or graph writes here."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

from .base import TurnContext


def output_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(b, dict) and b.get("type") == "text" for b in value
    ):
        return "\n".join(str(b.get("text", "")) for b in value)
    return "" if value is None else json.dumps(value, ensure_ascii=False)


def outcome(data: dict[str, Any]) -> dict[str, Any]:
    code = data.get("exit_code", data.get("exitCode"))
    error = data.get("error")
    failed = (
        error
        or data.get("is_error")
        or data.get("isError")
        or data.get("interrupted")
        or data.get("timed_out")
        or data.get("status") in ("failed", "error", "declined", "cancelled", "aborted")
        or code not in (None, 0)
    )
    info = {
        "status": "error" if failed else "ok",
        "truncated": bool(data.get("truncated") or data.get("isTruncated")),
    }
    if code is not None:
        info["exit_code"] = code
    if error:
        info["error"] = error
    if data.get("timed_out"):
        info["timed_out"] = True
    if isinstance(cwd := data.get("cwd"), str) and cwd:
        path = PurePath(cwd)
        if not path.is_absolute() and ".." not in path.parts:
            info["cwd"] = cwd
    return info


def _label(call: dict[str, Any]) -> str:
    if call["name"] == "bash":
        return call["input"]["command"]
    return f"{call['name']}({json.dumps(call['input'], ensure_ascii=False)})"


@dataclass
class NativeStream:
    ctx: TurnContext
    calls: dict[str, dict] = field(default_factory=dict)
    results: dict[str, dict] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    assistant: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    finished: bool = False

    def event(self, line: str) -> dict:
        try:
            ev = json.loads(line)
            if isinstance(ev, dict) and ev.get("type"):
                return ev
        except json.JSONDecodeError:
            pass
        if line.strip():
            self.gaps.append("invalid native JSON event")
        return {}

    def start(self, cid: str, name: str, args: Any) -> None:
        if not all(isinstance(s, str) and s.strip() for s in (cid, name)) or args is None:
            self.gaps.append(f"incomplete tool declaration: {name or '?'} ({cid or 'missing id'})")
            return
        if name in ("Bash", "bash"):
            if not isinstance(args, dict) or not isinstance(args.get("command"), str):
                self.gaps.append(f"missing bash command: {cid}")
                return
            name = "bash"
        call = {"id": cid, "name": name, "input": args}
        if cid in self.calls:
            if self.calls[cid] != call:
                raise ValueError(f"conflicting native tool declaration: {cid}")
            return
        self.calls[cid] = call
        self.pending.append(cid)
        self.assistant.extend(self.replies)
        self.replies.clear()
        self.ctx.emit_tool_start(_label(call))

    def complete(self, cid: str, output: Any, info: dict) -> None:
        if not isinstance(cid, str) or not cid.strip():
            self.gaps.append("tool result missing id")
            return
        result = {"output": output_text(output), "outcome": info}
        if cid in self.results and self.results[cid] != result:
            raise ValueError(f"conflicting native tool result: {cid}")
        self.results[cid] = result

    def flush(self) -> None:
        # All declarations on the current line have been seen. Overlapping
        # executions share one boundary, even if results arrived in reverse.
        if not self.pending or any(cid not in self.results for cid in self.pending):
            return
        calls = []
        for cid in self.pending:
            call = {**self.calls[cid], **self.results[cid]}
            info = call["outcome"]
            if call["name"] == "bash" and "exit_code" not in info and info["status"] == "ok":
                call["outcome"] = {**info, "status": "unknown"}
            calls.append(call)
        assistant = "\n".join(self.assistant)
        # A batch is a fork point before finish() reports the whole round.
        # Freeze only the gaps known so far; earlier clean nodes stay usable.
        self.ctx.batch_gaps = tuple(dict.fromkeys(self.gaps))
        if self.ctx.append_batch is not None:
            self.ctx.append_batch(calls, assistant)
        else:
            for call in calls:
                text = call["output"]
                if code := call["outcome"].get("exit_code"):
                    text = f"{text}\n[exit code: {code}]".lstrip()
                self.ctx.record_node(_label(call), text, assistant)
                assistant = ""
        self.pending.clear()
        self.assistant.clear()

    def finish(self, code: int) -> tuple[str, ...]:
        if code:
            self.gaps.append(f"native process exited {code}")
        if not self.finished:
            self.gaps.append("missing native turn completion")
        if self.pending:
            self.gaps.append(f"incomplete native batch: {', '.join(self.pending)}")
        for cid in self.pending:
            if cid not in self.results:
                self.gaps.append(f"missing tool result: {cid}")
        for cid in self.results:
            if cid not in self.calls:
                self.gaps.append(f"unpaired tool result: {cid}")
        return tuple(dict.fromkeys(self.gaps))


def stream(ctx: TurnContext, state: dict) -> NativeStream:
    if "native" not in state:
        state["native"] = NativeStream(ctx)
    return state["native"]
