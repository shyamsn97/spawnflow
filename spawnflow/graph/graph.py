"""Durable graph state machine on disk with O(1) frontier & watch indexes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from .agent import Agent, _mutation, _operation
from .store import ObjectStore, _atomic_write, uid
from .types import Event, Node, NodeState, Usage, _store_message

_Call = Callable[[str, dict[str, Any]], Any]

# Only these operations are callable over the owner interface.
_GRAPH_OPS = {
    "spawn",
    "agent",
    "agents",
    "top_level_agents",
    "put",
    "get",
    "get_entry",
    "list",
    "unread_count",
    "watchers_for",
    "events",
    "add_usage",
    "usage",
    "format_tree",
}
_NODE_OPS = {
    "inject",
    "set_idle",
    "set_done",
    "commit_step",
    "append",
    "record",
    "drop",
    "replace",
    "compact",
    "strip_reasoning",
}
_AGENT_OPS = _NODE_OPS | {"children", "watch", "unwatch", "tag", "fork"}
_AGENT_LISTS = {"agents", "top_level_agents", "watchers_for", "children"}


class Graph:
    """Durable graph state machine on disk with O(1) in-memory frontier & watch indexes."""

    def __init__(self, store: ObjectStore) -> None:
        self.store = store
        self.dir = store.root
        self.id = str(self.dir)
        self._call: _Call | None = None
        self._revision: bytes | None = None
        self._event_listener: Callable[[Event], None] | None = None
        self._kv_seen: dict[tuple[str, str], float] = {}
        self._inject_count: dict[str, int] = {}
        self._load_indexes()

    @classmethod
    def open(cls, path: str | Path, *, readonly: bool = False) -> Graph:
        return cls(ObjectStore(path, readonly=readonly))

    def acquire_writer(self) -> None:
        """Take exclusive ownership for the Engine and refresh under the lock."""
        with self.store._lock:
            self.store._acquire_writer()
            try:
                self._load_indexes()
                self._revision = self.store._revision
            except BaseException:
                self.store._release_writer()
                raise

    def release_writer(self) -> None:
        with self.store._lock:
            self.store._release_writer()

    def bind(self, call: _Call) -> None:
        """Route existing handles to the owner. A transport error never unbinds."""
        if not callable(call):
            raise TypeError("Expected a synchronous graph operation callback")
        with self.store._lock:
            if self.store._writer is not None:
                raise RuntimeError("Cannot bind the graph writer as a client")
            self.store._bound = True
            self._call = call

    def unbind(self) -> None:
        """Refresh this handle; the next offline edit must still acquire the writer."""
        with self.store._lock:
            if self._call is None:
                return
            self._revision = None
            self._load_indexes()
            self._kv_seen.clear()
            self._inject_count.clear()
            self._call = None
            self.store._bound = False

    def _remote(self, call: _Call, op: str, body: dict[str, Any]) -> Any:
        if isinstance(body.get("parent"), Agent):
            body["parent"] = body["parent"].id
        if body.get("workdir") is not None:
            body["workdir"] = str(Path(body["workdir"]).absolute())
        if body.get("agents") is not None:
            body["agents"] = [a.id for a in body["agents"]]
        if body.get("usage") is not None:
            body["usage"] = body["usage"].as_dict()
        if "step_msg_shas" in body:
            body["step_msg_shas"] = list(body["step_msg_shas"])
        result = call(op, body)
        if op in _NODE_OPS:
            return Node.from_obj(result, self.store.get_obj(result))
        if op in ("spawn", "agent", "fork"):
            return Agent(self, result)
        if op in _AGENT_LISTS:
            return [Agent(self, aid) for aid in result]
        if op == "put":
            return tuple(result)
        if op == "events":
            return [Event.from_dict(e) for e in result]
        if op == "usage":
            return Usage.from_dict(result)
        return result

    def dispatch(self, op: str, body: dict[str, Any]) -> Any:
        """Execute an allowlisted operation on the owner. Bodies use method keywords
        plus agent_id for Agent operations; agents and nodes cross as IDs and SHAs.
        """
        if self._call is not None:
            raise RuntimeError("Cannot dispatch on a bound client")
        args = dict(body)
        if op == "agent_data":
            return deepcopy(self._get_agent_data(**args))
        target: Graph | Agent
        if op in _GRAPH_OPS:
            target = self
        elif op in _AGENT_OPS:
            target = self.agent(args.pop("agent_id"))
            if op == "tag":
                return target.tag(**deepcopy(args.get("meta", {})))
        else:
            raise ValueError(f"Unknown graph operation {op!r}")
        if op == "usage" and args.get("agents") is not None:
            args["agents"] = [self.agent(aid) for aid in args["agents"]]
        if op in ("add_usage", "commit_step") and args.get("usage") is not None:
            args["usage"] = Usage.from_dict(args["usage"])
        if op in ("inject", "agents") and args.get("state") is not None:
            args["state"] = NodeState(args["state"])
        result = getattr(target, op)(**args)
        if isinstance(result, Node):
            return result.sha
        if isinstance(result, Agent):
            return result.id
        if op in _AGENT_LISTS:
            return [a.id for a in result]
        if op == "put":
            return list(result)
        if op == "events":
            return [e.as_dict() for e in result]
        if op == "usage":
            return result.as_dict()
        return result

    def _load_indexes(self) -> None:
        self._agents: dict[str, dict[str, Any]] = {}
        self._by_state: dict[NodeState, set[str]] = {
            NodeState.RUNNING: set(),
            NodeState.IDLE: set(),
            NodeState.DONE: set(),
        }
        self._children: dict[str | None, list[str]] = {}
        self._watchers: dict[str, set[str]] = {}
        self._spawn_keys: dict[tuple[str | None, str], str] = {}
        # Rebuild lazily; graphs without retried completions need no history scan.
        self._append_sources: dict[str, dict[str, str]] = {}
        self._extra_usage: Usage = Usage()
        self._seq = 0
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
        # Older record() calls marked only the event, not the immutable node.
        # Reuse this journal scan; don't reread it for every budget check.
        legacy = {aid for aid, rec in self._agents.items() if "turns" not in rec}
        self._legacy_recorded = set()
        if legacy:
            self._legacy_recorded = {
                e["sha"]
                for e in events
                if e.get("kind") == "step"
                and e.get("agent_id") in legacy
                and e.get("sha")
                and (e.get("data") or {}).get("recorded")
            }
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
        with self.store._lock:
            call = self._call
            if call is None:
                if agent_id not in self._agents:
                    self._agents[agent_id] = self.store.read_agent(agent_id)
                return self._agents[agent_id]
        return call("agent_data", {"agent_id": agent_id})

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

    # ---- offline graph history ----

    def workspaces(self) -> dict[Path, list[str]]:
        """Group agent IDs by their actual directory, not by identical file contents."""
        groups: dict[Path, list[str]] = {}
        for agent in self.agents():
            groups.setdefault(agent.workdir.resolve(), []).append(agent.id)
        return groups

    @contextmanager
    def _offline_writer(self) -> Iterator[None]:
        with self.store._lock:
            if self._call is not None or self.store._writer is not None:
                raise RuntimeError("Graph checkpoints and forks require an offline graph")
            with self.store._writing() as previous:
                if any((self.dir / ".attempts").glob("*.pending")):
                    raise RuntimeError("Resolve pending attempts before checkpointing or forking")
                if previous != self._revision:
                    self._load_indexes()
                self._revision = self.store._revision
                yield

    def checkpoint(self, *, include_external: Iterable[str | Path] = ()) -> str:
        """Capture an offline graph and return its checkpoint SHA. Stop external writers first."""
        with self._offline_writer():
            groups = self.workspaces()
            allowed = {Path(p).resolve() for p in include_external}
            for root, ids in groups.items():
                if not root.is_dir():
                    raise FileNotFoundError(f"Missing workspace: {root}")
                if root == self.dir:
                    raise ValueError("Cannot capture the graph directory as a workspace")
                if not self.store.is_managed_workdir(root) and root not in allowed:
                    raise ValueError(
                        f"External workspace {root} requires explicit include_external"
                    )
                for parent in root.parents:
                    if parent in groups:
                        raise ValueError(
                            f"Overlapping workspaces: {parent} {groups[parent]} and {root} {ids}"
                        )

            agents, kv = self.store.snapshot_records(self._agents)
            workspaces = [
                {"agents": ids, "tree_sha": self.store.snapshot_dir(root)}
                for root, ids in groups.items()
            ]
            journal = self.store.journal_prefix()
            if journal.count(b"\n") != self._seq:
                raise ValueError("Incomplete event log")
            info = dict(source_graph=self.id, event_seq=self._seq, created_at=time.time())
            sha = self.store.put_obj(
                "checkpoint",
                {
                    "version": 1,
                    **info,
                    "agents": agents,
                    "workspaces": workspaces,
                    "kv": kv,
                    "extra_usage": self._extra_usage.as_dict(),
                    "event_bytes": len(journal),
                    "event_digest": hashlib.sha256(journal).hexdigest(),
                },
            )
            # Backfill legacy history just once. Publish the marker only after Git retention.
            anchors = self.dir / "checkpoints" / ".retained-heads"
            previous = json.loads(anchors.read_bytes()) if anchors.exists() else []
            heads = [rec["head"] for rec in self._agents.values()]
            trees = {ws["tree_sha"] for ws in workspaces}
            self.store.retain_history(heads, trees, stop=previous)
            _atomic_write(anchors, json.dumps(heads).encode())
            _atomic_write(anchors.parent / sha, json.dumps(info).encode())
            return sha

    def checkpoints(self, prefix: str = "") -> list[dict[str, Any]]:
        """List published checkpoints in creation order, without reading workspaces."""
        if not re.fullmatch("[0-9a-fA-F]{0,64}", prefix):
            raise ValueError(f"Invalid checkpoint prefix: {prefix!r}")
        rows = [
            {**json.loads(p.read_bytes()), "sha": p.name}
            for p in (self.dir / "checkpoints").glob(prefix.lower() + "*")
            if re.fullmatch("[0-9a-f]{64}", p.name)
        ]
        return sorted(rows, key=lambda row: (row["created_at"], row["sha"]))

    def get_checkpoint(self, ref: str) -> dict[str, Any]:
        """Inspect saved records by checkpoint SHA or unambiguous prefix."""
        if not ref or not (matches := self.checkpoints(ref)):
            raise KeyError(f"Unknown checkpoint {ref!r}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous checkpoint prefix {ref!r}")
        sha = matches[0]["sha"]
        manifest = json.loads(self.store.verified_bytes(sha))
        if manifest.pop("_kind") != "checkpoint" or manifest["version"] != 1:
            raise ValueError("Unsupported graph checkpoint")
        for key in ("agents", "kv"):
            manifest[key] = {
                name: json.loads(self.store.verified_bytes(obj))
                for name, obj in manifest[key].items()
            }
        return {"sha": sha, **manifest}

    def fork(self, *, at: str, into: str | Path) -> Graph:
        """Restore a published checkpoint to a new, self-contained offline graph."""
        with self._offline_writer():
            saved = self.get_checkpoint(at)
            if os.path.lexists(into):
                raise FileExistsError(f"Fork destination already exists: {into}")
            dest = Path(into).resolve()
            roots = {self.dir, *self.workspaces()}
            roots.update(Path(r["workdir"]).resolve() for r in saved["agents"].values())
            if any(dest.is_relative_to(root) or root.is_relative_to(dest) for root in roots):
                raise ValueError(f"Fork destination overlaps source graph or workspace: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".spawnflow-fork-") as tmp:
                branch = Graph.open(tmp)
                with branch.store._writing():
                    branch._restore(self.store, saved, dest)
                # Exclusive reservation: never replace a concurrent fork or existing checkout.
                dest.mkdir()
                try:
                    Path(tmp).rename(dest)
                except OSError:
                    dest.rmdir()
                    raise
            return Graph.open(dest)

    def _restore(self, source: ObjectStore, saved: dict, dest: Path) -> None:
        """Populate a fresh staging graph. Only final paths belong in its agent records."""
        journal = source.journal_prefix(saved["event_bytes"])
        if hashlib.sha256(journal).hexdigest() != saved["event_digest"]:
            raise ValueError("Changed or truncated checkpoint event log")
        heads = {r["head"] for r in saved["agents"].values()}
        for seq, line in enumerate(journal.splitlines(), 1):
            event = json.loads(line)
            if event["seq"] != seq:
                raise ValueError("Invalid checkpoint event sequence")
            if event.get("sha"):
                heads.add(event["sha"])
            self._seq = seq
        if self._seq != saved["event_seq"]:
            raise ValueError("Incomplete event log")
        self.store.events_path.write_bytes(journal)
        trees = {ws["tree_sha"] for ws in saved["workspaces"]}
        self.store.retain_history(heads, trees, source=source)
        lineage = {key: saved[key] for key in ("source_graph", "event_seq", "sha")}
        (self.dir / "lineage.json").write_text(json.dumps(lineage))
        (self.dir / "extra_usage.json").write_text(json.dumps(saved["extra_usage"]))
        for key, entry in saved["kv"].items():
            _atomic_write(self.store._kv_path(key), json.dumps(entry).encode())
        for i, ws in enumerate(saved["workspaces"]):
            self.store.restore_tree(ws["tree_sha"], self.store.workdirs_dir / str(i))
            for aid in ws["agents"]:
                record = saved["agents"][aid]
                record["workdir"] = str(dest / "workdirs" / str(i))
                Agent._reset_session(record)
                self._register_agent(record)
                # A teammate may have changed the files since this agent's last turn.
                agent = self.agent(aid)
                head = agent.head
                if head.tree_sha != ws["tree_sha"]:
                    agent._commit(
                        op="restore",
                        state=agent.state,
                        message_shas=list(head.message_shas),
                        tree_sha=ws["tree_sha"],
                        meta=lineage,
                        event_kind="restore",
                        event_data=lineage,
                    )
        if self._agents.keys() != saved["agents"].keys():
            raise ValueError("Incomplete graph checkpoint")

    # ---- agent lifecycle ----

    @_mutation
    def spawn(
        self,
        profile: str,
        task: str,
        *,
        name: str | None = None,
        parent: Agent | str | None = None,
        workdir: str | Path | None = None,
        key: str | None = None,
        snapshot_workdir: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Agent:
        parent_id = parent.id if isinstance(parent, Agent) else parent
        if key is not None and (parent_id, key) in self._spawn_keys:
            return Agent(self, self._spawn_keys[(parent_id, key)])

        agent_id = uid("a")
        agent_name = name or f"{profile}-{len(self._agents)}"
        if workdir is not None:
            wd = Path(workdir).absolute()
        elif parent_id is not None:
            wd = Path(self._get_agent_data(parent_id)["workdir"])
        else:
            wd = self.store.workdirs_dir / agent_id
        wd.mkdir(parents=True, exist_ok=True)

        msha = _store_message(self.store, "user", task)
        tree_sha = (
            self.store.snapshot_dir(wd)
            if self.store.should_snapshot(wd, snapshot_workdir)
            else None
        )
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
        if meta and meta.get("capture_scope"):
            payload["meta"] = {"capture_scope": meta["capture_scope"]}
        head_sha = self.store.put_obj("snapshot", payload)

        meta = deepcopy(meta or {})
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
            "turns": 0,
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

    @_operation
    def agent(self, agent_id_or_name: str) -> Agent:
        if agent_id_or_name in self._agents:
            return Agent(self, agent_id_or_name)
        for aid, rec in self._agents.items():
            if rec.get("name") == agent_id_or_name:
                return Agent(self, aid)
        self._get_agent_data(agent_id_or_name)
        return Agent(self, agent_id_or_name)

    @_operation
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

    @_operation
    def top_level_agents(self) -> list[Agent]:
        return [Agent(self, aid) for aid in self._children.get(None, [])]

    # ---- hierarchical KV (`put`, `get`, `list`, watcher lookup) ----

    @_mutation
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

    @_operation
    def get(self, key: str) -> str | None:
        rec = self.store.get_kv(key)
        return None if rec is None else str(rec.get("value", ""))

    @_operation
    def get_entry(self, key: str) -> dict[str, Any] | None:
        return self.store.get_kv(key)

    @_operation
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

    @_operation
    def unread_count(self, agent_id: str, prefix: str) -> int:
        clean = prefix.lstrip("/")
        seen = self._kv_seen.get((agent_id, clean), 0.0)
        entries = self.store.list_kv(clean, after_ts=seen)
        return sum(1 for e in entries if e.get("author") != agent_id)

    @_operation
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

    @_operation
    def events(self, *, after_seq: int = 0) -> list[Event]:
        return [Event.from_dict(r) for r in self.store.read_events(after_seq=after_seq)]

    @_mutation
    def add_usage(self, usage: Usage, agent_id: str | None = None) -> None:
        """Charge usage to an agent, or to the unattributed bucket when no agent is given."""
        if usage.total_tokens == 0 and usage.cost_usd == 0.0:
            return
        if agent_id:
            data = dict(self._get_agent_data(agent_id))
            old = NodeState(data.get("state", NodeState.RUNNING))
            data["usage"] = (Usage.from_dict(data.get("usage")) + usage).as_dict()
            self._save_agent_data(agent_id, data, old_state=old)
            return
        self._extra_usage = self._extra_usage + usage
        target = self.dir / "extra_usage.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._extra_usage.as_dict()), encoding="utf-8")
        os.replace(tmp, target)

    @_operation
    def usage(self, agents: Iterable[Agent] | None = None) -> Usage:
        target = list(agents) if agents is not None else self.agents()
        total = Usage()
        for a in target:
            total = total + a.usage
        if agents is None:
            total = total + self._extra_usage
        return total

    @_operation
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
