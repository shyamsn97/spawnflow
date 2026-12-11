"""Agent handle: step commits, messaging, zero-copy forks, and lossless context editing."""

from __future__ import annotations

import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .store import uid
from .types import Message, Node, NodeState, Usage, Watch, _store_message

if TYPE_CHECKING:
    from .graph import Graph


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
    def head(self) -> Node:
        sha = str(self._data()["head"])
        return Node.from_obj(sha, self.graph.store.get_obj(sha))

    @property
    def state(self) -> NodeState:
        return NodeState(self._data().get("state", NodeState.RUNNING))

    @property
    def steps(self) -> int:
        """Number of executed step nodes on this agent (O(1) cached)."""
        data = self._data()
        if "steps" in data:
            return int(data["steps"])
        return sum(1 for n in self.nodes if n.op == "step")

    @property
    def nodes(self) -> list[Node]:
        """Ordered nodes from initial spawn/fork to current `head`."""
        chain: list[Node] = []
        sha: str | None = str(self._data()["head"])
        while sha is not None:
            node = Node.from_obj(sha, self.graph.store.get_obj(sha))
            chain.append(node)
            sha = node.parent
        chain.reverse()
        return chain

    @property
    def history(self) -> list[Node]:
        """Alias for `nodes`."""
        return self.nodes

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
        snap = self.head if at is None else Node.from_obj(at, self.graph.store.get_obj(at))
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
    ) -> Node:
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
        if op == "step":
            data["steps"] = int(data.get("steps", 0)) + 1
        self.graph._save_agent_data(self.id, data, old_state=old_state)

        snap = Node.from_obj(sha, payload)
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
    ) -> Node:
        if self.state == NodeState.DONE:
            raise ValueError(f"cannot message DONE agent {self.name!r} ({self.id})")
        head = self.head
        msha = _store_message(self.graph.store, "user", text)
        self.graph._inject_count[self.id] = self.graph._inject_count.get(self.id, 0) + 1
        return self._commit(
            op=reason,
            state=state,
            message_shas=[*head.message_shas, msha],
            tree_sha=head.tree_sha,
            meta={"from": from_agent_id} if from_agent_id else None,
            event_kind="message",
            event_data={"from_agent_id": from_agent_id, "text": text, "reason": reason},
        )

    def set_idle(self, *, reason: str = "idle") -> Node:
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

    def set_done(self, *, reason: str = "done") -> Node:
        head = self.head
        return self._commit(
            op="done",
            state=NodeState.DONE,
            message_shas=list(head.message_shas),
            tree_sha=head.tree_sha,
            meta={"reason": reason},
            event_kind="state",
            event_data={"reason": reason},
        )

    def commit_step(
        self,
        step_msg_shas: Sequence[str],
        *,
        base_msg_count: int,
        wants_idle: bool = False,
        wants_done: bool = False,
        idle_reason: str = "idle",
        usage: Usage | None = None,
        tree_sha: str | None = None,
        event_data: dict[str, Any] | None = None,
    ) -> Node:
        """Atomically commit a step's messages, preserving any messages injected mid-step."""
        head = self.head
        cut = min(base_msg_count, len(head.message_shas))
        trailing = head.message_shas[cut:]
        if wants_done:
            next_state = NodeState.DONE
        elif wants_idle and not trailing:
            next_state = NodeState.IDLE
        else:
            next_state = NodeState.RUNNING
        snap = self._commit(
            op="step",
            state=next_state,
            message_shas=[*head.message_shas[:cut], *step_msg_shas, *trailing],
            usage=usage,
            tree_sha=head.tree_sha if tree_sha is None else tree_sha,
            event_kind="step",
            event_data=event_data or {},
        )
        if next_state in (NodeState.IDLE, NodeState.DONE):
            self.graph._emit(
                "state",
                agent_id=self.id,
                sha=snap.sha,
                data={
                    "state": str(next_state),
                    "reason": "done" if next_state == NodeState.DONE else idle_reason,
                },
            )
        return snap

    def record(
        self,
        command: str,
        output: str,
        *,
        assistant: str = "",
        snapshot_workdir: bool = True,
    ) -> Node:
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
        snap = self.head if at is None else Node.from_obj(at, self.graph.store.get_obj(at))
        if snap.tree_sha is not None:
            files = self.graph.store.read_tree(snap.tree_sha)
            if rel_path in files:
                return self.graph.store.get_bytes(files[rel_path]).decode("utf-8")
        p = self.workdir / rel_path
        if p.exists():
            return p.read_text(encoding="utf-8")
        raise FileNotFoundError(f"{rel_path!r} not found in snapshot or workdir")

    def drop(self, index: int) -> Node:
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

    def replace(self, index: int, text: str) -> Node:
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
    ) -> Node:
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

    def strip_reasoning(self) -> Node:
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

        snap = self.head if at is None else Node.from_obj(at, self.graph.store.get_obj(at))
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
            "steps": 0,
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
