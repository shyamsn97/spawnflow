"""Core graph value types: NodeState, Usage, Message, Node, Watch, Event."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .store import ObjectStore


class NodeState(StrEnum):
    RUNNING = "RUNNING"
    IDLE = "IDLE"
    DONE = "DONE"


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "in": self.input_tokens,
            "out": self.output_tokens,
            "cached": self.cached_tokens,
            "usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Usage:
        if not d:
            return cls()
        return cls(
            input_tokens=int(d.get("in", 0)),
            output_tokens=int(d.get("out", 0)),
            cached_tokens=int(d.get("cached", 0)),
            cost_usd=float(d.get("usd", 0.0)),
        )


def _normalize_call(call: dict[str, Any]) -> dict[str, Any]:
    """Expose both structured arguments and the legacy Bash shortcuts."""
    tc = dict(call)
    if "name" not in tc and "command" in tc:
        tc["name"] = "bash"
    if tc.get("name") in ("bash", "Bash"):
        if "input" not in tc and "command" in tc:
            tc["input"] = {"command": tc["command"]}
            if tc.get("timeout") is not None:
                tc["input"]["timeout"] = tc["timeout"]
        args = tc.get("input")
        if isinstance(args, dict):
            for key in ("command", "timeout"):
                if key in args:
                    tc[key] = args[key]
    return tc


@dataclass(frozen=True)
class Message:
    sha: str
    role: str  # "user" | "assistant" | "tool"
    text: str
    tool_call: dict[str, Any] | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    call_id: str | None = None
    reasoning_items: tuple[dict[str, Any], ...] = ()
    usage: Usage = Usage()
    outcome: dict[str, Any] = field(default_factory=dict)

    @property
    def all_tool_calls(self) -> tuple[dict[str, Any], ...]:
        if self.tool_calls:
            return self.tool_calls
        return (self.tool_call,) if self.tool_call else ()

    @classmethod
    def from_obj(cls, sha: str, obj: dict[str, Any]) -> Message:
        calls = obj.get("tool_calls") or ()
        if not calls and obj.get("tool_call"):
            calls = (obj["tool_call"],)
        tcs = tuple(_normalize_call(tc) for tc in calls)
        return cls(
            sha=sha,
            role=obj["role"],
            text=obj.get("text", ""),
            tool_call=tcs[0] if tcs else None,
            tool_calls=tcs,
            call_id=obj.get("call_id"),
            reasoning_items=tuple(obj.get("reasoning_items") or ()),
            usage=Usage.from_dict(obj.get("usage")),
            outcome=dict(obj.get("outcome") or {}),
        )

    def as_obj(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "text": self.text}
        if calls := self.all_tool_calls:
            out["tool_calls"] = [_normalize_call(tc) for tc in calls]
            out["tool_call"] = out["tool_calls"][0]
        if self.call_id is not None:
            out["call_id"] = self.call_id
        if self.outcome:
            out["outcome"] = self.outcome
        if self.reasoning_items:
            out["reasoning_items"] = list(self.reasoning_items)
        if self.usage.total_tokens or self.usage.cached_tokens or self.usage.cost_usd:
            out["usage"] = self.usage.as_dict()
        return out


@dataclass(frozen=True)
class Node:
    """One immutable node in an `Agent`'s DAG timeline (stored in `objects/<sha>`)."""

    sha: str
    parent: str | None
    agent_id: str
    op: str
    state: NodeState
    message_shas: tuple[str, ...]
    tree_sha: str | None = None
    usage: Usage = Usage()
    ts: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_obj(cls, sha: str, obj: dict[str, Any]) -> Node:
        return cls(
            sha=sha,
            parent=obj.get("parent"),
            agent_id=obj["agent_id"],
            op=obj.get("op", "step"),
            state=NodeState(obj.get("state", NodeState.RUNNING)),
            message_shas=tuple(obj.get("message_shas") or ()),
            tree_sha=obj.get("tree_sha"),
            usage=Usage.from_dict(obj.get("usage")),
            ts=float(obj.get("ts", 0.0)),
            meta=dict(obj.get("meta") or {}),
        )


Snapshot = Node


@dataclass(frozen=True)
class Watch:
    prefix: str
    match: str | None = None

    def matches(self, key: str, value: str) -> bool:
        p = self.prefix.lstrip("/")
        if p and not (key == p.rstrip("/") or key.startswith(p)):
            return False
        if self.match is not None and self.match not in value and self.match not in key:
            return False
        return True

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"prefix": self.prefix}
        if self.match is not None:
            d["match"] = self.match
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Watch:
        return cls(prefix=str(d["prefix"]), match=d.get("match"))


@dataclass(frozen=True)
class Event:
    """One atomic graph mutation (or ephemeral live progress signal)."""

    seq: int
    ts: float
    kind: str  # "spawn" | "fork" | "step" | "message" | "edit" | "put" | "state" | "step_start" | "tool_start"
    agent_id: str | None = None
    sha: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    ephemeral: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "ts": self.ts,
            "kind": self.kind,
            "agent_id": self.agent_id,
            "sha": self.sha,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Event:
        return cls(
            seq=int(d["seq"]),
            ts=float(d["ts"]),
            kind=str(d["kind"]),
            agent_id=d.get("agent_id"),
            sha=d.get("sha"),
            data=dict(d.get("data") or {}),
        )


def _store_message(
    store: ObjectStore,
    role: str,
    text: str,
    *,
    tool_call: dict[str, Any] | None = None,
    tool_calls: Iterable[dict[str, Any]] | None = None,
    call_id: str | None = None,
    reasoning_items: Iterable[dict[str, Any]] | None = None,
    usage: Usage | None = None,
    outcome: dict[str, Any] | None = None,
) -> str:
    message = Message(
        sha="",
        role=role,
        text=text,
        tool_call=tool_call,
        tool_calls=tuple(tool_calls or ()),
        call_id=call_id,
        reasoning_items=tuple(reasoning_items or ()),
        usage=usage or Usage(),
        outcome=outcome or {},
    )
    return store.put_obj("message", message.as_obj())
