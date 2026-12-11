"""Lightweight stdlib HTTP + SSE `Server` — the single writer for `Graph` and `ObjectStore`.

The server NEVER runs bash, Docker, LLMs, or external agent CLIs. It owns:
- `Graph` state transitions, `ObjectStore` blobs, and per-agent leases (`/claim`, `/leases/<id>/*`)
- Agent CLI endpoints (`/spawn`, `/send`, `/put`, `/get`, `/list`, `/watch`, `/idle`, `/done`, `/node`, `/tool/*`)
- Optional host-side Python tools (`llm_query`, grading oracles)
- Live SSE event broadcasting (`GET /events`) and content-addressed blob sync (`GET/PUT /objects/<sha>`)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import queue
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .graph import Agent, Event, Graph, Message, NodeState, Usage, _store_message, uid
from .harness.bash import ensure_cli_shim

if TYPE_CHECKING:
    from .flow import Flow


@dataclass
class _Lease:
    id: str
    agent_id: str
    worker_id: str
    base_msg_count: int
    inject_before: int
    expires_at: float
    wants_idle: bool = False
    wants_done: bool = False
    had_record: bool = False


class _ServerHTTP(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], controller: Server) -> None:
        self.controller = controller
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _ServerHTTP

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, code: int, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _caller_id(self) -> str | None:
        return self.headers.get("X-RLM-Agent-Id") or None

    # ---- GET ----

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        ctrl = self.server.controller
        g = ctrl.graph
        caller = self._caller_id()
        try:
            if parsed.path == "/health":
                with ctrl._lock:
                    self._send(
                        200,
                        {
                            "ok": True,
                            "agents": len(g.agents()),
                            "running": len(g.agents(state=NodeState.RUNNING)),
                            "leases": len(ctrl._leases),
                        },
                    )
                return

            if parsed.path == "/events":
                since = int((qs.get("since") or ["0"])[0])
                self._serve_sse(since)
                return

            if parsed.path.startswith("/objects/"):
                sha = parsed.path[len("/objects/") :]
                p = g.store.obj_path(sha)
                if not p.exists():
                    self._send(404, {"error": f"object not found: {sha}"})
                    return
                self._send_bytes(200, p.read_bytes())
                return

            if parsed.path == "/status":
                with ctrl._lock:
                    rows = [
                        {
                            "id": a.id,
                            "name": a.name,
                            "profile": a.profile,
                            "state": a.state.value,
                            "parent_id": a.parent_id,
                            "workdir": str(a.workdir),
                        }
                        for a in g.agents()
                    ]
                self._send(200, {"agents": rows})
                return

            if parsed.path == "/get":
                key = (qs.get("key") or [""])[0]
                with ctrl._lock:
                    entry = g.get_entry(key)
                if entry is None:
                    self._send(404, {"error": f"key not found: {key}"})
                else:
                    self._send(200, entry)
                return

            if parsed.path == "/list":
                prefix = (qs.get("prefix") or [""])[0]
                with ctrl._lock:
                    entries = g.list(prefix, reader=caller)
                self._send(200, {"entries": entries})
                return

            if parsed.path == "/ctx":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                with ctrl._lock:
                    msgs = g.agent(caller).messages()
                summary = [
                    {
                        "index": i,
                        "role": m.role,
                        "chars": len(m.text),
                        "preview": m.text[:160].replace("\n", " "),
                    }
                    for i, m in enumerate(msgs)
                ]
                self._send(200, {"messages": summary})
                return

            if parsed.path == "/tools":
                tools = ctrl.flow.tools if ctrl.flow is not None else {}
                info = {}
                for name, fn in tools.items():
                    sig = inspect.signature(fn)
                    pub = [p for k, p in sig.parameters.items() if k != "_caller"]
                    info[name] = {
                        "signature": str(sig.replace(parameters=pub)),
                        "doc": (inspect.getdoc(fn) or "").strip(),
                    }
                self._send(200, {"tools": info})
                return

            self._send(404, {"error": f"unknown endpoint {parsed.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    # ---- PUT (object sync) ----

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        ctrl = self.server.controller
        try:
            if parsed.path.startswith("/objects/"):
                sha = parsed.path[len("/objects/") :]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                p = ctrl.graph.store.obj_path(sha)
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    p.write_bytes(raw)
                self._send(200, {"ok": True, "sha": sha})
                return
            self._send(404, {"error": f"unknown endpoint {parsed.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    # ---- POST ----

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        ctrl = self.server.controller
        g = ctrl.graph
        caller = self._caller_id()
        try:
            body = self._read_json()

            # ---- Worker Lease API ----
            if parsed.path == "/claim":
                worker_id = str(body.get("worker_id") or uid("w"))
                profiles = body.get("profiles")
                agent_id = body.get("agent_id")
                claimed = ctrl.claim(
                    worker_id=worker_id,
                    profiles=set(profiles) if profiles else None,
                    agent_id=str(agent_id) if agent_id else None,
                )
                if claimed is None:
                    self.send_response(204)
                    self.end_headers()
                    return
                self._send(200, claimed)
                return

            if parsed.path.startswith("/leases/"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) != 3:
                    self._send(404, {"error": f"unknown lease endpoint {parsed.path}"})
                    return
                _, lease_id, action = parts
                code, res = ctrl.handle_lease_action(lease_id, action, body)
                self._send(code, res)
                return

            # ---- Agent CLI API ----
            if parsed.path == "/idle":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                ctrl.mark_idle_requested(caller)
                self._send(200, {"ok": True, "state": "IDLE"})
                return

            if parsed.path == "/done":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                ctrl.mark_done_requested(caller)
                self._send(200, {"ok": True, "state": "DONE"})
                return

            if parsed.path == "/node":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                command = str(body.get("command", "")).strip()
                output = str(body.get("output", ""))
                assistant = str(body.get("assistant", ""))
                snap_arg = body.get("snapshot")
                sha = ctrl.record_node_for_agent(
                    caller,
                    command,
                    output,
                    assistant=assistant,
                    snapshot=None if snap_arg is None else bool(snap_arg),
                )
                self._send(200, {"ok": True, "sha": sha})
                return

            if parsed.path == "/spawn":
                task = str(body.get("task", "")).strip()
                if not task:
                    self._send(400, {"error": "task is required"})
                    return
                code, res = ctrl.spawn_agent(caller, body)
                self._send(code, res)
                return

            if parsed.path == "/send":
                target_id = str(body.get("target", "")).strip()
                text = str(body.get("message", ""))
                if not target_id or not text:
                    self._send(400, {"error": "target and message are required"})
                    return
                with ctrl._lock:
                    target = _resolve_agent(g, target_id)
                    prefix = f"[from {g.agent(caller).name} ({caller})]: " if caller else ""
                    try:
                        target.inject(prefix + text, from_agent_id=caller, reason="send")
                    except ValueError as exc:
                        self._send(409, {"error": str(exc)})
                        return
                self._send(200, {"ok": True, "target": target.id})
                return

            if parsed.path == "/put":
                key = str(body.get("key", ""))
                value = str(body.get("value", ""))
                if_absent = bool(body.get("if_absent", False))
                with ctrl._lock:
                    final_key, created = g.put(key, value, if_absent=if_absent, author=caller)
                    if not created:
                        self._send(
                            409,
                            {"created": False, "key": final_key, "existing": g.get(final_key)},
                        )
                        return
                self._send(200, {"created": True, "key": final_key})
                return

            if parsed.path == "/watch":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                prefix = str(body.get("prefix", ""))
                match = body.get("match")
                with ctrl._lock:
                    g.agent(caller).watch(prefix, match=match)
                self._send(200, {"ok": True, "prefix": prefix, "match": match})
                return

            if parsed.path == "/unwatch":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                prefix = str(body.get("prefix", ""))
                with ctrl._lock:
                    g.agent(caller).unwatch(prefix)
                self._send(200, {"ok": True, "prefix": prefix})
                return

            if parsed.path == "/drop":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                with ctrl._lock:
                    g.agent(caller).drop(int(body["index"]))
                self._send(200, {"ok": True})
                return

            if parsed.path == "/replace":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                with ctrl._lock:
                    g.agent(caller).replace(int(body["index"]), str(body.get("text", "")))
                self._send(200, {"ok": True})
                return

            if parsed.path.startswith("/tool/"):
                tool_name = parsed.path[len("/tool/") :]
                tools = ctrl.flow.tools if ctrl.flow is not None else {}
                fn = tools.get(tool_name)
                if fn is None:
                    self._send(404, {"error": f"unknown tool {tool_name!r}"})
                    return
                kwargs = dict(body) if isinstance(body, dict) else {}
                if "_caller" in inspect.signature(fn).parameters and "_caller" not in kwargs:
                    kwargs["_caller"] = caller
                res = fn(**kwargs)
                if inspect.isawaitable(res):
                    if ctrl.loop is None:
                        res = asyncio.run(res)
                    else:
                        res = asyncio.run_coroutine_threadsafe(res, ctrl.loop).result()
                self._send(200, {"result": res})
                return

            self._send(404, {"error": f"unknown endpoint {parsed.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _serve_sse(self, since: int) -> None:
        ctrl = self.server.controller
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = ctrl.subscribe_sse()
        try:
            for ev in ctrl.graph.events(since=since):
                self.wfile.write(f"data: {json.dumps(ev.as_dict())}\n\n".encode())
            self.wfile.flush()
            while not ctrl._closed:
                try:
                    ev = q.get(timeout=1.0)
                    self.wfile.write(f"data: {json.dumps(ev.as_dict())}\n\n".encode())
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            ctrl.unsubscribe_sse(q)


def _resolve_agent(g: Graph, target: str) -> Agent:
    if target in g._agents:
        return g.agent(target)
    matches = [a for a in g.agents() if a.name == target]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"ambiguous agent name {target!r}; pass the agent id")
    raise KeyError(f"unknown agent {target!r}")


class Server:
    """Single-writer HTTP + SSE coordinator for one `Graph`."""

    def __init__(
        self,
        graph: Graph,
        *,
        flow: Flow | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        lease_ttl: float = 900.0,
    ) -> None:
        self.graph = graph
        self.flow = flow
        self.loop = loop
        self.lease_ttl = lease_ttl
        self.bin_dir = ensure_cli_shim(graph.dir / ".bin")

        self._lock = threading.RLock()
        self._leases: dict[str, _Lease] = {}
        self._agent_leases: dict[str, str] = {}
        self._sse_subs: list[queue.Queue[Event]] = []
        self._closed = False

        self._httpd = _ServerHTTP((host, port), self)
        self.host, self.port = self._httpd.server_address[:2]
        self.url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def start(self) -> Server:
        self._thread.start()
        return self

    def close(self) -> None:
        self._closed = True
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> Server:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ---- SSE pub/sub ----

    def subscribe_sse(self) -> queue.Queue[Event]:
        q: queue.Queue[Event] = queue.Queue()
        with self._lock:
            self._sse_subs.append(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue[Event]) -> None:
        with self._lock:
            if q in self._sse_subs:
                self._sse_subs.remove(q)

    def broadcast_event(self, event: Event) -> None:
        with self._lock:
            subs = list(self._sse_subs)
        for q in subs:
            q.put(event)

    # ---- Lease management ----

    def _expire_leases(self) -> None:
        now = time.monotonic()
        expired = [lid for lid, ls in self._leases.items() if ls.expires_at <= now]
        for lid in expired:
            ls = self._leases.pop(lid)
            if self._agent_leases.get(ls.agent_id) == lid:
                del self._agent_leases[ls.agent_id]

    def has_active_lease(self, agent_id: str) -> bool:
        with self._lock:
            self._expire_leases()
            return agent_id in self._agent_leases

    def release_agent(self, agent_id: str) -> None:
        with self._lock:
            lid = self._agent_leases.pop(agent_id, None)
            if lid is not None:
                self._leases.pop(lid, None)

    def mark_idle_requested(self, agent_id: str) -> None:
        with self._lock:
            lid = self._agent_leases.get(agent_id)
            if lid and lid in self._leases:
                self._leases[lid].wants_idle = True

    def mark_done_requested(self, agent_id: str) -> None:
        with self._lock:
            lid = self._agent_leases.get(agent_id)
            if lid and lid in self._leases:
                self._leases[lid].wants_done = True

    def record_node_for_agent(
        self,
        agent_id: str,
        command: str,
        output: str,
        *,
        assistant: str = "",
        snapshot: bool | None = None,
    ) -> str:
        with self._lock:
            agent = self.graph.agent(agent_id)
            prof = self.flow.profiles.get(agent.profile) if self.flow is not None else None
            snap_flag = (prof.snapshot_workdir if prof else True) if snapshot is None else snapshot
            node = agent.record(command, output, assistant=assistant, snapshot_workdir=snap_flag)
            lid = self._agent_leases.get(agent_id)
            if lid and lid in self._leases:
                self._leases[lid].had_record = True
            return node.sha

    def spawn_agent(self, caller: str | None, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        g = self.graph
        task = str(body.get("task", "")).strip()
        with self._lock:
            parent = g.agent(caller) if caller else None
            profiles = self.flow.profiles if self.flow is not None else {}
            default_prof = parent.profile if parent else (next(iter(profiles)) if profiles else "")
            profile = str(body.get("profile") or default_prof)
            if profiles and profile not in profiles:
                return 400, {"error": f"unknown profile {profile!r}"}
            if parent is not None and self.flow is not None:
                refused = self.flow._before_launch(g, parent, task, profile)
                if refused is not None:
                    return 403, {"error": refused}
            snap_wd = profiles[profile].snapshot_workdir if profile in profiles else False
            if body.get("fork") and parent is not None:
                child = parent.fork(
                    name=body.get("name"),
                    profile=profile,
                    workdir=body.get("workdir"),
                    key=body.get("key"),
                    task=task,
                    shared_workdir=bool(body.get("shared_workdir", False)),
                )
            else:
                child = g.spawn(
                    profile,
                    task,
                    name=body.get("name"),
                    parent=parent,
                    workdir=body.get("workdir"),
                    key=body.get("key"),
                    snapshot_workdir=snap_wd,
                )
            return 200, {"id": child.id, "name": child.name, "profile": child.profile}

    def _meter_line(self, agent: Agent) -> str:
        g = self.graph
        steps = agent.steps + 1
        u = agent.usage
        parts = [f"turn {steps}", f"{u.total_tokens:,} tok"]
        for w in agent.watches:
            unread = g.unread_count(agent.id, w.prefix)
            if unread:
                parts.append(f"{w.prefix or 'kv'}: {unread} new")
        kids = agent.children()
        if kids:
            running_k = sum(1 for c in kids if c.state == NodeState.RUNNING)
            idle_k = len(kids) - running_k
            parts.append(f"children: {running_k} running, {idle_k} idle")
        return f"[{' | '.join(parts)}]"

    def claim(
        self,
        *,
        worker_id: str,
        profiles: set[str] | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any] | None:
        g = self.graph
        with self._lock:
            self._expire_leases()
            candidates = (
                [g.agent(agent_id)]
                if agent_id and agent_id in g._agents
                else g.agents(state=NodeState.RUNNING)
            )
            chosen: Agent | None = None
            for a in candidates:
                if a.state != NodeState.RUNNING:
                    continue
                if a.id in self._agent_leases:
                    continue
                if profiles is not None and a.profile not in profiles:
                    continue
                chosen = a
                break
            if chosen is None:
                return None

            lease_id = uid("ls")
            lease = _Lease(
                id=lease_id,
                agent_id=chosen.id,
                worker_id=worker_id,
                base_msg_count=len(chosen.head.message_shas),
                inject_before=g._inject_count.get(chosen.id, 0),
                expires_at=time.monotonic() + self.lease_ttl,
            )
            self._leases[lease_id] = lease
            self._agent_leases[chosen.id] = lease_id

            g._emit("step_start", agent_id=chosen.id, ephemeral=True)
            prof = self.flow.profiles.get(chosen.profile) if self.flow is not None else None
            system = prof.system_prompt() if prof is not None else ""
            parent_meta: dict[str, Any] = {}
            if chosen.meta.get("forked_from"):
                fid = str(chosen.meta["forked_from"])
                if fid in g._agents:
                    parent_meta = dict(g.agent(fid).meta)

            return {
                "lease_id": lease_id,
                "agent_id": chosen.id,
                "name": chosen.name,
                "profile": chosen.profile,
                "workdir": str(chosen.workdir),
                "bin_dir": str(self.bin_dir),
                "graph_dir": str(g.dir),
                "system": system,
                "meter": self._meter_line(chosen),
                "messages": [m.as_obj() for m in chosen.messages()],
                "meta": dict(chosen.meta),
                "parent_meta": parent_meta,
                "tree_sha": chosen.head.tree_sha,
            }

    def handle_lease_action(
        self, lease_id: str, action: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        g = self.graph
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return 404, {"error": f"unknown or expired lease {lease_id!r}"}
            agent = g.agent(lease.agent_id)

            if action == "heartbeat":
                lease.expires_at = time.monotonic() + self.lease_ttl
                return 200, {"ok": True}

            if action == "release":
                self._leases.pop(lease_id, None)
                if self._agent_leases.get(lease.agent_id) == lease_id:
                    del self._agent_leases[lease.agent_id]
                return 200, {"ok": True}

            if action == "event":
                kind = str(body.get("kind", "tool_start"))
                data = body.get("data") or {}
                g._emit(kind, agent_id=agent.id, data=data, ephemeral=True)
                return 200, {"ok": True}

            if action == "node":
                cmd = str(body.get("command", ""))
                out = str(body.get("output", ""))
                asst = str(body.get("assistant", ""))
                node = agent.record(cmd, out, assistant=asst, snapshot_workdir=False)
                lease.had_record = True
                return 200, {"ok": True, "sha": node.sha}

            if action == "meta":
                if isinstance(body, dict) and body:
                    agent.tag(**body)
                return 200, {"ok": True}

            if action == "strip_reasoning":
                agent.strip_reasoning()
                return 200, {"messages": [m.as_obj() for m in agent.messages()]}

            if action == "commit":
                self._leases.pop(lease_id, None)
                if self._agent_leases.get(lease.agent_id) == lease_id:
                    del self._agent_leases[lease.agent_id]

                usage = Usage.from_dict(body.get("usage"))
                raw_msgs = body.get("messages") or []
                msg_shas: list[str] = []
                if raw_msgs:
                    for rm in raw_msgs:
                        msg_shas.append(
                            _store_message(
                                g.store,
                                str(rm["role"]),
                                str(rm.get("text", "")),
                                tool_calls=rm.get("tool_calls") or None,
                                call_id=rm.get("call_id"),
                                reasoning_items=rm.get("reasoning_items") or None,
                                usage=Usage.from_dict(rm.get("usage")) if rm.get("usage") else None,
                            )
                        )
                else:
                    msg_shas.append(
                        _store_message(g.store, "assistant", str(body.get("text", "")), usage=usage)
                    )

                prof = self.flow.profiles.get(agent.profile) if self.flow is not None else None
                snap_wd = bool(prof.snapshot_workdir) if prof is not None else False
                tree_sha = body.get("tree_sha")
                if tree_sha is None:
                    tree_sha = (
                        g.store.snapshot_dir(agent.workdir)
                        if snap_wd and agent.workdir.exists()
                        else agent.head.tree_sha
                    )

                wants_idle = bool(body.get("wants_idle", False)) or lease.wants_idle
                wants_done = bool(body.get("wants_done", False)) or lease.wants_done
                idle_reason = str(body.get("idle_reason", "idle"))
                event_data = body.get("event_data") or {}

                if lease.had_record:
                    has_new_mail = g._inject_count.get(agent.id, 0) > lease.inject_before
                    base_count = len(agent.head.message_shas)
                    wants_idle = wants_idle and not has_new_mail
                else:
                    base_count = lease.base_msg_count

                snap = agent.commit_step(
                    msg_shas,
                    base_msg_count=base_count,
                    wants_idle=wants_idle,
                    wants_done=wants_done,
                    idle_reason=idle_reason,
                    usage=usage,
                    tree_sha=tree_sha,
                    event_data=event_data,
                )
                return 200, {"ok": True, "sha": snap.sha, "state": str(snap.state)}

            return 404, {"error": f"unknown lease action {action!r}"}


def _message_from_wire(d: dict[str, Any]) -> Message:
    return Message.from_obj("", d)
