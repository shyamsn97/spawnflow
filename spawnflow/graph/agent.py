"""Agent handle: step commits, messaging, zero-copy forks, and lossless context editing."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Sequence
from functools import partial, wraps
from inspect import signature
from pathlib import Path
from types import EllipsisType
from typing import TYPE_CHECKING, Any

from .store import uid
from .types import Message, Node, NodeState, Usage, Watch, _store_message

if TYPE_CHECKING:
    from .graph import Graph


def _operation(method: Callable, *, write: bool = False) -> Callable:
    """Route a public Graph/Agent operation before it reads any cached state."""
    sig = signature(method)
    op = method.__name__

    @wraps(method)
    def routed(self: Graph | Agent, *args: Any, **kwargs: Any) -> Any:
        graph = self.graph if isinstance(self, Agent) else self
        with graph.store._lock:
            call = graph._call
            if call is None:
                if not write:
                    return method(self, *args, **kwargs)
                with graph.store._writing() as previous:
                    if graph._revision != previous:
                        graph._load_indexes()
                    graph._revision = graph.store._revision
                    return method(self, *args, **kwargs)
            if write and graph.store.readonly:
                raise PermissionError("Graph was opened with readonly=True")

        # Don't hold the local lock over a synchronous transport call.
        body = sig.bind(self, *args, **kwargs).arguments
        del body["self"]
        if isinstance(self, Agent):
            body["agent_id"] = self.id
        return graph._remote(call, op, body)

    return routed


_mutation = partial(_operation, write=True)


def _step_meta(gaps: list[str] | None) -> dict[str, Any]:
    if gaps is None:
        return {}
    if not isinstance(gaps, list) or any(not isinstance(g, str) or not g.strip() for g in gaps):
        raise ValueError("gaps must be a list of non-empty strings")
    return {"gaps": list(gaps), "complete": False} if gaps else {}


def _completed_call(call: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(call, dict):
        raise ValueError("each call must be an object")
    name, args, cid = call.get("name"), call.get("input"), call.get("id")
    if not isinstance(name, str) or not name.strip() or args is None:
        raise ValueError("provide a command or a tool name and JSON input")
    if name in ("bash", "Bash") and (
        not isinstance(args, dict) or not isinstance(args.get("command"), str)
    ):
        raise ValueError("Bash requires a command string")
    if cid is not None and (not isinstance(cid, str) or not cid.strip()):
        raise ValueError("call id must be a non-empty string")
    if not isinstance(call.get("output"), str):
        raise ValueError("each completed call requires a text output")
    result = call.get("outcome")
    if result is not None and not isinstance(result, dict):
        raise ValueError("outcome must be a JSON object")
    return dict(id=cid, name=name, input=args, output=call["output"], outcome=result or {})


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
        """Number of step nodes on this agent, including recorded tool batches."""
        data = self._data()
        if "steps" in data:
            return int(data["steps"])
        return sum(1 for n in self.nodes if n.op == "step")

    @property
    def turns(self) -> int:
        """Harness rounds closed by `commit_step`. Recorded tool batches are not rounds."""
        return self._turn_count()

    def _turn_count(self) -> int:
        data = self._data()
        if "turns" in data:
            return int(data["turns"])
        return sum(
            1
            for node in self.nodes
            if node.op == "step"
            and node.agent_id == self.id
            and not node.meta.get("recorded")
            and node.sha not in self.graph._legacy_recorded
        )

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
        # Wait/status requests need the last reply, not every prior tool output.
        for sha in reversed(self.head.message_shas):
            msg = self.graph.store.get_obj(sha)
            if msg["role"] == "assistant" and (text := msg.get("text", "").strip()):
                return text
        return ""

    def depth(self) -> int:
        d = 0
        pid = self.parent_id
        while pid is not None:
            d += 1
            pid = self.graph._get_agent_data(pid).get("parent_id")
        return d

    @_operation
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
        count_turn: bool = False,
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
        if op == "step" and (scope := (data.get("meta") or {}).get("capture_scope")):
            meta = {**(meta or {}), "capture_scope": scope}
        if meta:
            payload["meta"] = dict(meta)
        sha = self.graph.store.put_obj("snapshot", payload)

        old_state = NodeState(data.get("state", NodeState.RUNNING))
        data["head"] = sha
        data["state"] = str(state)
        if op == "step":
            data["steps"] = int(data.get("steps", 0)) + 1
        if count_turn:
            data["turns"] = self._turn_count() + 1
        self.graph._save_agent_data(self.id, data, old_state=old_state)
        if meta and "source_id" in meta:
            self.graph._append_sources[self.id][meta["source_id"]] = sha

        snap = Node.from_obj(sha, payload)
        if event_kind is not None:
            self.graph._emit(
                event_kind,
                agent_id=self.id,
                sha=sha,
                data={"state": str(state), **(event_data or {})},
            )
        return snap

    @_mutation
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

    @_mutation
    def set_idle(self, *, reason: str = "idle") -> Node:
        if self.state == NodeState.DONE:
            raise ValueError(f"cannot idle DONE agent {self.id}")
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

    @_mutation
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

    @_mutation
    def commit_step(
        self,
        step_msg_shas: Sequence[str],
        *,
        base_msg_count: int,
        wants_idle: bool = False,
        wants_done: bool = False,
        idle_reason: str = "idle",
        usage: Usage | None = None,
        tree_sha: str | None | EllipsisType = ...,
        event_data: dict[str, Any] | None = None,
        attempt_id: str | None = None,
        gaps: list[str] | None = None,
    ) -> Node:
        """Preserve mid-step mail. Omit tree_sha to inherit; None means uncaptured."""
        if self.state == NodeState.DONE:
            raise ValueError(f"cannot commit a step for DONE agent {self.id}")
        head = self.head
        cut = min(base_msg_count, len(head.message_shas))
        trailing = head.message_shas[cut:]
        if wants_done:
            next_state = NodeState.DONE
        elif wants_idle and not trailing:
            next_state = NodeState.IDLE
        else:
            next_state = NodeState.RUNNING
        meta = _step_meta(gaps)
        if attempt_id is not None:
            meta["attempt_id"] = attempt_id
        snap = self._commit(
            op="step",
            state=next_state,
            message_shas=[*head.message_shas[:cut], *step_msg_shas, *trailing],
            usage=usage,
            tree_sha=head.tree_sha if tree_sha is ... else tree_sha,
            meta=meta,
            event_kind="step",
            event_data=event_data or {},
            count_turn=True,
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

    def _prior_append(self, source_id: str, digest: str) -> Node | None:
        index = self.graph._append_sources
        if self.id not in index:
            index[self.id] = {
                n.meta["source_id"]: n.sha
                for n in self.history
                if n.agent_id == self.id and "source_id" in n.meta
            }
        sha = index[self.id].get(source_id)
        if sha is None:
            return None
        node = Node.from_obj(sha, self.graph.store.get_obj(sha))
        if node.meta["source_digest"] != digest:
            raise ValueError(f"conflicting payload for source_id {source_id!r}")
        return node

    @_mutation
    def append(
        self,
        command: str | None = None,
        output: str = "",
        *,
        tool: str | None = None,
        input: Any = None,
        call_id: str | None = None,
        assistant: str = "",
        exit_code: int | None = None,
        cwd: str | None = None,
        outcome: dict[str, Any] | None = None,
        snapshot_workdir: bool | None = None,
        calls: list[dict[str, Any]] | None = None,
        source_id: str | None = None,
        gaps: list[str] | None = None,
    ) -> Node:
        """Append completed work as one step, without executing it or changing state.

        Provide a Bash command, a tool and its input, or an ordered batch of
        {id, name, input, output, outcome} calls. Retry with the same agent-scoped
        source_id to retrieve the original node without recapturing files.
        """
        if not isinstance(assistant, str):
            raise ValueError("assistant must be text")
        if calls is None:
            if command is not None:
                if tool is not None or input is not None:
                    raise ValueError("command and tool/input are mutually exclusive")
                tool, input = "bash", {"command": command}
            call = _completed_call(
                dict(id=call_id, name=tool, input=input, output=output, outcome=outcome)
            )
            result = dict(call["outcome"])
            if exit_code is not None:
                result["exit_code"] = exit_code
            if cwd is not None:
                result["cwd"] = cwd
            calls = [{**call, "outcome": result}]
        else:
            if not isinstance(calls, list) or not calls:
                raise ValueError("calls must be a non-empty list")
            if output != "" or any(
                v is not None for v in (command, tool, input, call_id, exit_code, cwd, outcome)
            ):
                raise ValueError("calls cannot be combined with single-call arguments")
            calls = [_completed_call(call) for call in calls]
            ids = [call["id"] for call in calls]
            if None in ids or len(set(ids)) != len(ids):
                raise ValueError("each call in a batch requires a unique id")

        meta = _step_meta(gaps)
        # Fingerprint the observation, not generated IDs or the writer's snapshot policy.
        payload = [assistant, calls, meta]
        try:
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"expected JSON input and outcome: {exc}") from exc
        if source_id is not None:
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("source_id must be a non-empty string")
            digest = hashlib.sha256(encoded.encode()).hexdigest()
            if prior := self._prior_append(source_id, digest):
                return prior
            meta.update(source_id=source_id, source_digest=digest)
        meta["recorded"] = True
        if self.state == NodeState.DONE:
            raise ValueError(f"cannot append to DONE agent {self.id}")

        head = self.head
        store = self.graph.store
        tools = [dict(id=c["id"] or uid("tc"), name=c["name"], input=c["input"]) for c in calls]
        shas = [_store_message(store, "assistant", assistant, tool_calls=tools)]
        for tc, call in zip(tools, calls, strict=True):
            shas.append(
                _store_message(
                    store, "tool", call["output"], call_id=tc["id"], outcome=call["outcome"]
                )
            )
        tree_sha = None
        if store.should_snapshot(self.workdir, snapshot_workdir):
            if not self.workdir.is_dir():
                raise FileNotFoundError(f"Missing workspace: {self.workdir}")
            tree_sha = store.snapshot_dir(self.workdir)
        previews = [
            (tc["input"]["command"] if tc["name"] in ("bash", "Bash") else tc["name"])[:120]
            for tc in tools
        ]
        return self._commit(
            op="step",
            state=self.state,
            message_shas=[*head.message_shas, *shas],
            tree_sha=tree_sha,
            meta=meta,
            event_kind="step",
            event_data={"tool_calls": previews, "recorded": True},
        )

    record = append

    def read_file(self, rel_path: str, *, at: str | None = None) -> str:
        """Read saved files. Only an implicit current read may fall back to live files."""
        snap = self.head if at is None else Node.from_obj(at, self.graph.store.get_obj(at))
        if snap.tree_sha is not None:
            files = self.graph.store.read_tree(snap.tree_sha)
            if rel_path in files:
                return self.graph.store.get_bytes(files[rel_path]).decode("utf-8")
        if at is not None:
            raise FileNotFoundError(f"{rel_path!r} not captured at {at}")
        p = self.workdir / rel_path
        if p.exists():
            return p.read_text(encoding="utf-8")
        raise FileNotFoundError(f"{rel_path!r} not found in snapshot or workdir")

    @_mutation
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

    @_mutation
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
            outcome=old.outcome,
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

    @_mutation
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

    @_mutation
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
                    outcome=m.outcome,
                    usage=m.usage,
                )
            new_shas.append(msha)
        return self._commit(
            op="strip_reasoning",
            state=self.state,
            message_shas=new_shas,
            tree_sha=head.tree_sha,
        )

    @_mutation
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

    @_mutation
    def unwatch(self, prefix: str) -> None:
        clean = prefix.lstrip("/")
        data = dict(self._data())
        watches = [
            Watch.from_dict(w) for w in (data.get("watches") or ()) if w.get("prefix") != clean
        ]
        data["watches"] = [w.as_dict() for w in watches]
        self.graph._save_agent_data(self.id, data)
        self.graph._unindex_watch(self.id, clean)

    @_mutation
    def tag(self, **meta: Any) -> None:
        data = dict(self._data())
        cur = dict(data.get("meta") or {})
        cur.update(meta)
        data["meta"] = cur
        self.graph._save_agent_data(self.id, data)

    @staticmethod
    def _reset_session(record: dict[str, Any]) -> None:
        """History can cross branches, but a live harness session cannot."""
        record["restored"] = True
        meta = record.setdefault("meta", {})
        for key in (
            "session_id",
            "claude_session_id",
            "claude_session_cost_usd",
            "codex_thread_id",
            "pi_session_id",
            "acp_session_id",
            "native_session",
            "last_hooks",
            meta.pop("_session_meta_key", None),
        ):
            meta.pop(key, None)

    def _fork_point(self, at: str | None) -> Node:
        """Validate only the selected prefix, including inherited ancestors."""
        history = self.history
        target = history[-1] if at is None else next((n for n in history if n.sha == at), None)
        if target is None:
            raise ValueError(f"Node {at!r} is not in the history of agent {self.id}")
        last_valid = "none"
        for node in history:
            if gaps := node.meta.get("gaps"):
                raise ValueError(
                    f"Capture gap at {node.sha}: {'; '.join(gaps)}; last valid node: {last_valid}"
                )
            if node is target:
                break
            if node.tree_sha is not None:
                last_valid = node.sha
        if at is not None and target.tree_sha is None:
            raise ValueError(f"No workspace snapshot at {at}; last valid node: {last_valid}")
        return target

    @_mutation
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

        snap = self._fork_point(at)
        new_id = uid("a")
        branch_name = name or f"{self.name}-fork-{new_id[-4:]}"
        if workdir is not None:
            dst_dir = Path(workdir).absolute()
        elif shared_workdir:
            dst_dir = self.workdir
        else:
            dst_dir = self.graph.store.workdirs_dir / new_id

        dst = dst_dir.resolve()
        if at is not None:
            if shared_workdir or dst == self.workdir.resolve():
                raise ValueError("A historical fork requires a separate workspace")
            if workdir is not None and any(
                dst.is_relative_to(root) or root.is_relative_to(dst)
                for root in self.graph.workspaces()
            ):
                raise ValueError("Historical fork destination overlaps an existing workspace")
            if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
                raise FileExistsError(f"Historical fork requires an empty directory: {dst}")

        if dst == self.workdir.resolve():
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
            "turns": 0,
            "watches": watches,
            "meta": meta,
        }
        self._reset_session(record)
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
