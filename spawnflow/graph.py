"""Graph state machine: `Graph`, `Agent`, `Event`, `Message`, `Snapshot`, `NodeState`, `Usage`, `Watch`."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .store import ObjectStore, uid


class NodeState(StrEnum):
    RUNNING = "RUNNING"
    IDLE = "IDLE"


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

    @property
    def all_tool_calls(self) -> tuple[dict[str, Any], ...]:
        if self.tool_calls:
            return self.tool_calls
        return (self.tool_call,) if self.tool_call else ()

    @classmethod
    def from_obj(cls, sha: str, obj: dict[str, Any]) -> Message:
        tcs = tuple(obj.get("tool_calls") or ())
        tc = obj.get("tool_call") or (tcs[0] if tcs else None)
        return cls(
            sha=sha,
            role=obj["role"],
            text=obj.get("text", ""),
            tool_call=tc,
            tool_calls=tcs,
            call_id=obj.get("call_id"),
            reasoning_items=tuple(obj.get("reasoning_items") or ()),
            usage=Usage.from_dict(obj.get("usage")),
        )


@dataclass(frozen=True)
class Snapshot:
    """One immutable point in an `Agent`'s history (stored in `objects/<sha>`)."""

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
    def from_obj(cls, sha: str, obj: dict[str, Any]) -> Snapshot:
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
) -> str:
    payload: dict[str, Any] = {"role": role, "text": text}
    tcs = list(tool_calls) if tool_calls is not None else ([tool_call] if tool_call else [])
    if tcs:
        payload["tool_calls"] = tcs
        payload["tool_call"] = tcs[0]
    if call_id is not None:
        payload["call_id"] = call_id
    if reasoning_items:
        payload["reasoning_items"] = list(reasoning_items)
    if usage is not None and (
        usage.input_tokens or usage.output_tokens or usage.cached_tokens or usage.cost_usd
    ):
        payload["usage"] = usage.as_dict()
    return store.put_obj("message", payload)


class Agent:
    """Handle to one spawned agent inside a `Graph`."""

    def __init__(self, graph: Graph, agent_id: str) -> None:
        self.graph = graph
        self.id = agent_id

    def _data(self) -> dict[str, Any]:
        return self.graph._get_agent_data(self.id)

    @property
    def name(self) -> str:
        return str(self._data()["name"])

    @property
    def profile(self) -> str:
        return str(self._data()["profile"])

    @property
    def parent_id(self) -> str | None:
        return self._data().get("parent_id")

    @property
    def workdir(self) -> Path:
        return Path(self._data()["workdir"])

    @property
    def created_at(self) -> float:
        return float(self._data().get("created_at", 0.0))

    @property
    def meta(self) -> dict[str, Any]:
        return dict(self._data().get("meta") or {})

    @property
    def watches(self) -> tuple[Watch, ...]:
        return tuple(Watch.from_dict(w) for w in (self._data().get("watches") or ()))

    @property
    def head(self) -> Snapshot:
        sha = str(self._data()["head"])
        return Snapshot.from_obj(sha, self.graph.store.get_obj(sha))

    @property
    def state(self) -> NodeState:
        return NodeState(self._data().get("state", NodeState.RUNNING))

    @property
    def history(self) -> list[Snapshot]:
        """Ordered snapshots from initial spawn/fork to current `head`."""
        chain: list[Snapshot] = []
        sha: str | None = str(self._data()["head"])
        while sha is not None:
            snap = Snapshot.from_obj(sha, self.graph.store.get_obj(sha))
            chain.append(snap)
            sha = snap.parent
        chain.reverse()
        return chain

    @property
    def usage(self) -> Usage:
        raw = self._data().get("usage")
        if raw is not None:
            return Usage.from_dict(raw)
        total = Usage()
        for snap in self.history:
            total = total + snap.usage
        return total

    def messages(self, *, at: str | None = None) -> list[Message]:
        snap = self.head if at is None else Snapshot.from_obj(at, self.graph.store.get_obj(at))
        return [
            Message.from_obj(msha, self.graph.store.get_obj(msha)) for msha in snap.message_shas
        ]

    @property
    def last_message(self) -> str:
        for m in reversed(self.messages()):
            if m.role == "assistant" and m.text.strip():
                return m.text.strip()
        return ""

    def depth(self) -> int:
        d = 0
        pid = self.parent_id
        while pid is not None:
            d += 1
            pid = self.graph._get_agent_data(pid).get("parent_id")
        return d

    def children(self) -> list[Agent]:
        return [Agent(self.graph, cid) for cid in self.graph._children.get(self.id, [])]

    def subtree(self) -> list[Agent]:
        out = [self]
        for c in self.children():
            out.extend(c.subtree())
        return out

    # ---- mutations (all go through Graph._commit_snapshot / Graph._emit) ----

    def _commit(
        self,
        *,
        op: str,
        state: NodeState,
        message_shas: list[str],
        usage: Usage | None = None,
        tree_sha: str | None = None,
        meta: dict[str, Any] | None = None,
        event_kind: str | None = None,
        event_data: dict[str, Any] | None = None,
    ) -> Snapshot:
        data = dict(self._data())
        parent_sha = data.get("head")
        ts = time.time()
        payload: dict[str, Any] = {
            "parent": parent_sha,
            "agent_id": self.id,
            "op": op,
            "state": str(state),
            "message_shas": list(message_shas),
            "ts": ts,
        }
        if tree_sha is not None:
            payload["tree_sha"] = tree_sha
        if usage is not None and (
            usage.input_tokens or usage.output_tokens or usage.cached_tokens or usage.cost_usd
        ):
            payload["usage"] = usage.as_dict()
            prev_u = Usage.from_dict(data.get("usage"))
            data["usage"] = (prev_u + usage).as_dict()
        if meta:
            payload["meta"] = dict(meta)
        sha = self.graph.store.put_obj("snapshot", payload)

        old_state = NodeState(data.get("state", NodeState.RUNNING))
        data["head"] = sha
        data["state"] = str(state)
        self.graph._save_agent_data(self.id, data, old_state=old_state)

        snap = Snapshot.from_obj(sha, payload)
        if event_kind is not None:
            self.graph._emit(
                event_kind,
                agent_id=self.id,
                sha=sha,
                data={"state": str(state), **(event_data or {})},
            )
        return snap

    def inject(
        self,
        text: str,
        *,
        from_agent_id: str | None = None,
        reason: str = "inject",
        state: NodeState = NodeState.RUNNING,
    ) -> Snapshot:
        head = self.head
        msha = _store_message(self.graph.store, "user", text)
        return self._commit(
            op=reason,
            state=state,
            message_shas=[*head.message_shas, msha],
            tree_sha=head.tree_sha,
            meta={"from": from_agent_id} if from_agent_id else None,
            event_kind="message",
            event_data={"from_agent_id": from_agent_id, "text": text, "reason": reason},
        )

    def set_idle(self, *, reason: str = "idle") -> Snapshot:
        head = self.head
        return self._commit(
            op="idle",
            state=NodeState.IDLE,
            message_shas=list(head.message_shas),
            tree_sha=head.tree_sha,
            meta={"reason": reason},
            event_kind="state",
            event_data={"reason": reason},
        )

    def record(
        self,
        command: str,
        output: str,
        *,
        assistant: str = "",
        snapshot_workdir: bool = True,
    ) -> Snapshot:
        """Record a scripted bash turn (and optional workspace snapshot) onto this agent."""
        head = self.head
        tc_id = uid("tc")
        tc = {"id": tc_id, "command": command}
        a_sha = _store_message(self.graph.store, "assistant", assistant, tool_calls=(tc,))
        t_sha = _store_message(self.graph.store, "tool", output, call_id=tc_id)
        tree_sha = (
            self.graph.store.snapshot_dir(self.workdir)
            if snapshot_workdir and self.workdir.exists()
            else head.tree_sha
        )
        return self._commit(
            op="step",
            state=self.state,
            message_shas=[*head.message_shas, a_sha, t_sha],
            tree_sha=tree_sha,
            event_kind="step",
            event_data={"tool_calls": [command[:120]], "recorded": True},
        )

    def read_file(self, rel_path: str, *, at: str | None = None) -> str:
        """Read a file from snapshot `at` (default: current `head`) or fallback to `workdir`."""
        snap = self.head if at is None else Snapshot.from_obj(at, self.graph.store.get_obj(at))
        if snap.tree_sha is not None:
            files = self.graph.store.read_tree(snap.tree_sha)
            if rel_path in files:
                return self.graph.store.get_bytes(files[rel_path]).decode("utf-8")
        p = self.workdir / rel_path
        if p.exists():
            return p.read_text(encoding="utf-8")
        raise FileNotFoundError(f"{rel_path!r} not found in snapshot or workdir")

    def drop(self, index: int) -> Snapshot:
        head = self.head
        shas = list(head.message_shas)
        if index < 0 or index >= len(shas):
            raise IndexError(f"message index {index} out of range (0..{len(shas) - 1})")
        del shas[index]
        return self._commit(
            op="drop",
            state=self.state,
            message_shas=shas,
            tree_sha=head.tree_sha,
            meta={"index": index},
            event_kind="edit",
            event_data={"op": "drop", "index": index},
        )

    def replace(self, index: int, text: str) -> Snapshot:
        head = self.head
        shas = list(head.message_shas)
        if index < 0 or index >= len(shas):
            raise IndexError(f"message index {index} out of range (0..{len(shas) - 1})")
        old = Message.from_obj(shas[index], self.graph.store.get_obj(shas[index]))
        new_sha = _store_message(
            self.graph.store,
            old.role,
            text,
            tool_calls=old.all_tool_calls or None,
            call_id=old.call_id,
        )
        shas[index] = new_sha
        return self._commit(
            op="replace",
            state=self.state,
            message_shas=shas,
            tree_sha=head.tree_sha,
            meta={"index": index},
            event_kind="edit",
            event_data={"op": "replace", "index": index},
        )

    def compact(
        self,
        summary: str,
        *,
        keep_head: int = 1,
        keep_tail: int = 6,
    ) -> Snapshot:
        """Losslessly compact the active context: keep head + summary + recent tail without splitting tool pairs."""
        head = self.head
        shas = list(head.message_shas)
        if len(shas) <= keep_head + keep_tail + 1:
            return head
        msgs = [Message.from_obj(msha, self.graph.store.get_obj(msha)) for msha in shas]
        tail_start = max(keep_head, len(shas) - keep_tail)
        # Never cut in the middle of an (assistant tool_call, tool result) pair
        while tail_start > keep_head and msgs[tail_start].role == "tool":
            tail_start -= 1
        if tail_start <= keep_head:
            return head
        summary_sha = _store_message(
            self.graph.store,
            "user",
            f"[compacted turns {keep_head}..{tail_start - 1}]\n{summary}",
        )
        new_shas = shas[:keep_head] + [summary_sha] + shas[tail_start:]
        return self._commit(
            op="compact",
            state=self.state,
            message_shas=new_shas,
            tree_sha=head.tree_sha,
            meta={
                "dropped": tail_start - keep_head,
                "kept_head": keep_head,
                "kept_tail": len(shas) - tail_start,
            },
            event_kind="edit",
            event_data={"op": "compact", "dropped": tail_start - keep_head},
        )

    def strip_reasoning(self) -> Snapshot:
        head = self.head
        new_shas: list[str] = []
        for msha in head.message_shas:
            m = Message.from_obj(msha, self.graph.store.get_obj(msha))
            if m.reasoning_items:
                msha = _store_message(
                    self.graph.store,
                    m.role,
                    m.text,
                    tool_calls=m.all_tool_calls or None,
                    call_id=m.call_id,
                    usage=m.usage,
                )
            new_shas.append(msha)
        return self._commit(
            op="strip_reasoning",
            state=self.state,
            message_shas=new_shas,
            tree_sha=head.tree_sha,
        )

    def watch(self, prefix: str, *, match: str | None = None) -> None:
        clean = prefix.lstrip("/")
        data = dict(self._data())
        watches = [Watch.from_dict(w) for w in (data.get("watches") or ())]
        target = Watch(prefix=clean, match=match)
        if target not in watches:
            watches.append(target)
            data["watches"] = [w.as_dict() for w in watches]
            self.graph._save_agent_data(self.id, data)
            self.graph._index_watch(self.id, clean)

    def unwatch(self, prefix: str) -> None:
        clean = prefix.lstrip("/")
        data = dict(self._data())
        watches = [
            Watch.from_dict(w) for w in (data.get("watches") or ()) if w.get("prefix") != clean
        ]
        data["watches"] = [w.as_dict() for w in watches]
        self.graph._save_agent_data(self.id, data)
        self.graph._unindex_watch(self.id, clean)

    def tag(self, **meta: Any) -> None:
        data = dict(self._data())
        cur = dict(data.get("meta") or {})
        cur.update(meta)
        data["meta"] = cur
        self.graph._save_agent_data(self.id, data)

    def fork(
        self,
        *,
        at: str | None = None,
        name: str | None = None,
        profile: str | None = None,
        workdir: str | Path | None = None,
        key: str | None = None,
        task: str | None = None,
        shared_workdir: bool = False,
        inherit_watches: bool = False,
    ) -> Agent:
        """Branch a new `Agent` from snapshot `at` (default: current `head`), sharing context zero-copy."""
        if key is not None:
            existing = self.graph._spawn_keys.get((self.id, key))
            if existing is not None:
                return Agent(self.graph, existing)

        snap = self.head if at is None else Snapshot.from_obj(at, self.graph.store.get_obj(at))
        new_id = uid("a")
        branch_name = name or f"{self.name}-fork-{new_id[-4:]}"
        if workdir is not None:
            dst_dir = Path(workdir)
        elif shared_workdir:
            dst_dir = self.workdir
        else:
            dst_dir = self.graph.store.workdirs_dir / new_id

        if dst_dir.resolve() == self.workdir.resolve():
            dst_dir.mkdir(parents=True, exist_ok=True)
        elif snap.tree_sha is not None:
            self.graph.store.restore_tree(snap.tree_sha, dst_dir)
        elif self.workdir.exists():
            shutil.copytree(self.workdir, dst_dir, dirs_exist_ok=True)
        else:
            dst_dir.mkdir(parents=True, exist_ok=True)

        msg_shas = list(snap.message_shas)
        if task:
            msg_shas.append(_store_message(self.graph.store, "user", task))

        watches = [w.as_dict() for w in self.watches] if inherit_watches else []
        ts = time.time()
        meta: dict[str, Any] = {"forked_from": self.id, "at": snap.sha}
        if key is not None:
            meta["spawn_key"] = key
        payload: dict[str, Any] = {
            "parent": snap.sha,
            "agent_id": new_id,
            "op": "fork",
            "state": str(NodeState.RUNNING),
            "message_shas": msg_shas,
            "ts": ts,
            "meta": dict(meta),
        }
        if snap.tree_sha is not None:
            payload["tree_sha"] = snap.tree_sha
        head_sha = self.graph.store.put_obj("snapshot", payload)

        record = {
            "id": new_id,
            "name": branch_name,
            "profile": profile or self.profile,
            "parent_id": self.id,
            "workdir": str(dst_dir),
            "head": head_sha,
            "state": str(NodeState.RUNNING),
            "created_at": ts,
            "usage": Usage().as_dict(),
            "watches": watches,
            "meta": meta,
        }
        self.graph._register_agent(record)
        self.graph._emit(
            "fork",
            agent_id=new_id,
            sha=head_sha,
            data={
                "from_agent_id": self.id,
                "at_sha": snap.sha,
                "name": branch_name,
                "key": key,
                "state": str(NodeState.RUNNING),
            },
        )
        return Agent(self.graph, new_id)

    def __repr__(self) -> str:
        return f"Agent(id={self.id!r}, name={self.name!r}, state={self.state.value})"


class Graph:
    """Durable graph state machine on disk with O(1) in-memory frontier & watch indexes."""

    def __init__(self, store: ObjectStore) -> None:
        self.store = store
        self.dir = store.root
        self.id = str(self.dir.resolve())
        self._agents: dict[str, dict[str, Any]] = {}
        self._by_state: dict[NodeState, set[str]] = {
            NodeState.RUNNING: set(),
            NodeState.IDLE: set(),
        }
        self._children: dict[str | None, list[str]] = {}
        self._watchers: dict[str, set[str]] = {}
        self._spawn_keys: dict[tuple[str | None, str], str] = {}
        self._kv_seen: dict[tuple[str, str], float] = {}
        self._extra_usage: Usage = Usage()
        self._seq = 0
        self._event_listener: Callable[[Event], None] | None = None
        self._load_indexes()

    @classmethod
    def open(cls, path: str | Path, *, readonly: bool = False) -> Graph:
        return cls(ObjectStore(path, readonly=readonly))

    def _load_indexes(self) -> None:
        for rec in self.store.list_agents():
            aid = str(rec["id"])
            self._agents[aid] = rec
            st = NodeState(rec.get("state", NodeState.RUNNING))
            self._by_state[st].add(aid)
            pid = rec.get("parent_id")
            self._children.setdefault(pid, []).append(aid)
            spawn_key = (rec.get("meta") or {}).get("spawn_key")
            if spawn_key is not None:
                self._spawn_keys[(pid, str(spawn_key))] = aid
            for w in rec.get("watches") or ():
                self._index_watch(aid, str(w["prefix"]))
        events = self.store.read_events()
        if events:
            self._seq = max(int(e.get("seq", 0)) for e in events)
        extra_path = self.dir / "extra_usage.json"
        if extra_path.exists():
            try:
                self._extra_usage = Usage.from_dict(
                    json.loads(extra_path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError):
                pass

    def _index_watch(self, agent_id: str, prefix: str) -> None:
        self._watchers.setdefault(prefix, set()).add(agent_id)

    def _unindex_watch(self, agent_id: str, prefix: str) -> None:
        s = self._watchers.get(prefix)
        if s is not None:
            s.discard(agent_id)
            if not s:
                del self._watchers[prefix]

    def _get_agent_data(self, agent_id: str) -> dict[str, Any]:
        if agent_id not in self._agents:
            self._agents[agent_id] = self.store.read_agent(agent_id)
        return self._agents[agent_id]

    def _save_agent_data(
        self, agent_id: str, data: dict[str, Any], *, old_state: NodeState | None = None
    ) -> None:
        self.store.write_agent(agent_id, data)
        self._agents[agent_id] = data
        new_state = NodeState(data.get("state", NodeState.RUNNING))
        if old_state is not None and old_state != new_state:
            self._by_state[old_state].discard(agent_id)
        self._by_state[new_state].add(agent_id)

    def _register_agent(self, record: dict[str, Any]) -> None:
        aid = str(record["id"])
        self.store.write_agent(aid, record)
        self._agents[aid] = record
        st = NodeState(record.get("state", NodeState.RUNNING))
        self._by_state[st].add(aid)
        pid = record.get("parent_id")
        self._children.setdefault(pid, []).append(aid)
        spawn_key = (record.get("meta") or {}).get("spawn_key")
        if spawn_key is not None:
            self._spawn_keys[(pid, str(spawn_key))] = aid
        for w in record.get("watches") or ():
            self._index_watch(aid, str(w["prefix"]))

    def _emit(
        self,
        kind: str,
        *,
        agent_id: str | None = None,
        sha: str | None = None,
        data: dict[str, Any] | None = None,
        ephemeral: bool = False,
    ) -> Event:
        ts = time.time()
        if ephemeral:
            ev = Event(
                seq=self._seq,
                ts=ts,
                kind=kind,
                agent_id=agent_id,
                sha=sha,
                data=dict(data or {}),
                ephemeral=True,
            )
        else:
            self._seq += 1
            ev = Event(
                seq=self._seq,
                ts=ts,
                kind=kind,
                agent_id=agent_id,
                sha=sha,
                data=dict(data or {}),
                ephemeral=False,
            )
            self.store.append_event(ev.as_dict())
        if self._event_listener is not None:
            self._event_listener(ev)
        return ev

    # ---- public Graph API ----

    def spawn(
        self,
        profile: str,
        task: str,
        *,
        name: str | None = None,
        parent: Agent | str | None = None,
        workdir: str | Path | None = None,
        key: str | None = None,
        snapshot_workdir: bool = False,
    ) -> Agent:
        parent_id = parent.id if isinstance(parent, Agent) else parent
        if key is not None and (parent_id, key) in self._spawn_keys:
            return Agent(self, self._spawn_keys[(parent_id, key)])

        agent_id = uid("a")
        agent_name = name or f"{profile}-{len(self._agents)}"
        if workdir is not None:
            wd = Path(workdir)
        elif parent_id is not None:
            wd = Path(self._get_agent_data(parent_id)["workdir"])
        else:
            wd = self.store.workdirs_dir / agent_id
        wd.mkdir(parents=True, exist_ok=True)

        msha = _store_message(self.store, "user", task)
        tree_sha = self.store.snapshot_dir(wd) if snapshot_workdir else None
        ts = time.time()
        payload: dict[str, Any] = {
            "parent": None,
            "agent_id": agent_id,
            "op": "spawn",
            "state": str(NodeState.RUNNING),
            "message_shas": [msha],
            "ts": ts,
        }
        if tree_sha is not None:
            payload["tree_sha"] = tree_sha
        head_sha = self.store.put_obj("snapshot", payload)

        meta: dict[str, Any] = {}
        if key is not None:
            meta["spawn_key"] = key
        record = {
            "id": agent_id,
            "name": agent_name,
            "profile": profile,
            "parent_id": parent_id,
            "workdir": str(wd),
            "head": head_sha,
            "state": str(NodeState.RUNNING),
            "created_at": ts,
            "usage": Usage().as_dict(),
            "watches": [],
            "meta": meta,
        }
        self._register_agent(record)
        self._emit(
            "spawn",
            agent_id=agent_id,
            sha=head_sha,
            data={
                "profile": profile,
                "name": agent_name,
                "parent_id": parent_id,
                "task": task,
                "workdir": str(wd),
                "key": key,
                "state": str(NodeState.RUNNING),
            },
        )
        return Agent(self, agent_id)

    def agent(self, agent_id_or_name: str) -> Agent:
        if agent_id_or_name in self._agents:
            return Agent(self, agent_id_or_name)
        for aid, rec in self._agents.items():
            if rec.get("name") == agent_id_or_name:
                return Agent(self, aid)
        self._get_agent_data(agent_id_or_name)
        return Agent(self, agent_id_or_name)

    def agents(self, *, state: NodeState | None = None) -> list[Agent]:
        if state is not None:
            ids = sorted(
                self._by_state[state],
                key=lambda aid: (self._agents[aid].get("created_at", 0.0), aid),
            )
            return [Agent(self, aid) for aid in ids]
        ids = sorted(
            self._agents,
            key=lambda aid: (self._agents[aid].get("created_at", 0.0), aid),
        )
        return [Agent(self, aid) for aid in ids]

    def top_level_agents(self) -> list[Agent]:
        return [Agent(self, aid) for aid in self._children.get(None, [])]

    # ---- hierarchical KV (`put`, `get`, `list`, watcher lookup) ----

    def put(
        self,
        key: str,
        value: str,
        *,
        if_absent: bool = False,
        author: str | None = None,
    ) -> tuple[str, bool]:
        final_key, created, ts = self.store.put_kv(key, value, if_absent=if_absent, author=author)
        if created:
            self._emit(
                "put",
                agent_id=author,
                data={"key": final_key, "value": value, "ts": ts},
            )
        return final_key, created

    def get(self, key: str) -> str | None:
        rec = self.store.get_kv(key)
        return None if rec is None else str(rec.get("value", ""))

    def get_entry(self, key: str) -> dict[str, Any] | None:
        return self.store.get_kv(key)

    def list(
        self,
        prefix: str = "",
        *,
        after_ts: float = 0.0,
        reader: str | None = None,
    ) -> list[dict[str, Any]]:
        entries = self.store.list_kv(prefix, after_ts=after_ts)
        if reader is not None:
            clean = prefix.lstrip("/")
            latest = max((float(e.get("ts", 0.0)) for e in entries), default=time.time())
            self._kv_seen[(reader, clean)] = max(self._kv_seen.get((reader, clean), 0.0), latest)
        return entries

    def unread_count(self, agent_id: str, prefix: str) -> int:
        clean = prefix.lstrip("/")
        seen = self._kv_seen.get((agent_id, clean), 0.0)
        entries = self.store.list_kv(clean, after_ts=seen)
        return sum(1 for e in entries if e.get("author") != agent_id)

    def watchers_for(self, key: str, value: str, *, author: str | None = None) -> list[Agent]:
        matched_ids: set[str] = set()
        for prefix, agent_ids in self._watchers.items():
            if not prefix or key == prefix.rstrip("/") or key.startswith(prefix):
                for aid in agent_ids:
                    if aid == author or aid in matched_ids:
                        continue
                    ag = Agent(self, aid)
                    if any(w.matches(key, value) for w in ag.watches):
                        matched_ids.add(aid)
        return [Agent(self, aid) for aid in sorted(matched_ids)]

    # ---- replay, accounting, formatting ----

    def events(self, *, after_seq: int = 0) -> list[Event]:
        return [Event.from_dict(r) for r in self.store.read_events(after_seq=after_seq)]

    def add_usage(self, usage: Usage) -> None:
        """Record out-of-band usage (e.g. `llm_query` host tool calls) into durable graph totals."""
        self.store._rw()
        if usage.total_tokens == 0 and usage.cost_usd == 0.0:
            return
        self._extra_usage = self._extra_usage + usage
        target = self.dir / "extra_usage.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._extra_usage.as_dict()), encoding="utf-8")
        os.replace(tmp, target)

    def usage(self, agents: Iterable[Agent] | None = None) -> Usage:
        target = list(agents) if agents is not None else self.agents()
        total = Usage()
        for a in target:
            total = total + a.usage
        if agents is None:
            total = total + self._extra_usage
        return total

    def format_tree(self) -> str:
        lines: list[str] = []

        def walk(a: Agent, prefix: str, is_last: bool) -> None:
            branch = "└── " if is_last else "├── "
            u = a.usage
            steps = sum(1 for s in a.history if s.op == "step")
            tag = f"{a.name} ({a.id}) [{a.state.value} · {steps} steps · {u.total_tokens:,} tok]"
            lines.append(f"{prefix}{branch}{tag}" if prefix else tag)
            kids = a.children()
            child_prefix = prefix + ("    " if is_last else "│   ") if prefix else "  "
            for i, c in enumerate(kids):
                walk(c, child_prefix, i == len(kids) - 1)

        tops = self.top_level_agents()
        for i, top in enumerate(tops):
            walk(top, "", i == len(tops) - 1)
        return "\n".join(lines)
