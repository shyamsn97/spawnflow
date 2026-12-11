"""Durable graph state machine on disk with O(1) frontier & watch indexes."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .agent import Agent
from .store import ObjectStore, uid
from .types import Event, NodeState, Usage, _store_message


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
            NodeState.DONE: set(),
        }
        self._children: dict[str | None, list[str]] = {}
        self._watchers: dict[str, set[str]] = {}
        self._spawn_keys: dict[tuple[str | None, str], str] = {}
        self._kv_seen: dict[tuple[str, str], float] = {}
        self._inject_count: dict[str, int] = {}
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
            "steps": 0,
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
            prev_seen = self._kv_seen.get((reader, clean), 0.0)
            entries = [
                {**e, "new": float(e.get("ts", 0.0)) > prev_seen and e.get("author") != reader}
                for e in entries
            ]
            latest = max((float(e.get("ts", 0.0)) for e in entries), default=time.time())
            self._kv_seen[(reader, clean)] = max(prev_seen, latest)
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
            tag = f"{a.name} ({a.id}) [{a.state.value} · {a.steps} steps · {u.total_tokens:,} tok]"
            lines.append(f"{prefix}{branch}{tag}" if prefix else tag)
            kids = a.children()
            child_prefix = prefix + ("    " if is_last else "│   ") if prefix else "  "
            for i, c in enumerate(kids):
                walk(c, child_prefix, i == len(kids) - 1)

        tops = self.top_level_agents()
        for i, top in enumerate(tops):
            walk(top, "", i == len(tops) - 1)
        return "\n".join(lines)
