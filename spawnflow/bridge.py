"""Stdlib HTTP/1.1 bridge server backing the `rlm` CLI inside agent bash sessions."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .graph import Graph

if TYPE_CHECKING:
    from .flow import Flow


class _BridgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        addr: tuple[str, int],
        graph: Graph,
        flow: Flow,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.graph = graph
        self.flow = flow
        self.loop = loop
        super().__init__(addr, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _BridgeServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _caller_id(self) -> str | None:
        return self.headers.get("X-RLM-Agent-Id") or None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        g = self.server.graph
        flow = self.server.flow
        caller = self._caller_id()
        try:
            if parsed.path == "/status":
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
                entry = g.get_entry(key)
                if entry is None:
                    self._send(404, {"error": f"key not found: {key}"})
                else:
                    self._send(200, entry)
                return

            if parsed.path == "/list":
                prefix = (qs.get("prefix") or [""])[0]
                entries = g.list(prefix, reader=caller)
                self._send(200, {"entries": entries})
                return

            if parsed.path == "/ctx":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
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
                info: dict[str, Any] = {}
                for name, fn in flow.tools.items():
                    info[name] = {
                        "signature": str(inspect.signature(fn)),
                        "doc": (inspect.getdoc(fn) or "").strip(),
                    }
                self._send(200, {"tools": info})
                return

            self._send(404, {"error": f"unknown endpoint {parsed.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        g = self.server.graph
        flow = self.server.flow
        caller = self._caller_id()
        try:
            body = self._read_json()

            if parsed.path == "/idle":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                flow._request_idle(caller)
                self._send(200, {"ok": True, "state": "IDLE"})
                return

            if parsed.path == "/spawn":
                task = str(body.get("task", "")).strip()
                if not task:
                    self._send(400, {"error": "task is required"})
                    return
                parent = g.agent(caller) if caller else None
                profile = str(
                    body.get("profile") or (parent.profile if parent else next(iter(flow.profiles)))
                )
                if profile not in flow.profiles:
                    self._send(400, {"error": f"unknown profile {profile!r}"})
                    return
                if parent is not None:
                    refused = flow._before_launch(g, parent, task, profile)
                    if refused is not None:
                        self._send(403, {"error": refused})
                        return
                prof = flow.profiles[profile]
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
                        snapshot_workdir=prof.snapshot_workdir,
                    )
                self._send(200, {"id": child.id, "name": child.name, "profile": child.profile})
                return

            if parsed.path == "/send":
                target_id = str(body.get("target", "")).strip()
                text = str(body.get("message", ""))
                if not target_id or not text:
                    self._send(400, {"error": "target and message are required"})
                    return
                target = _resolve_agent(g, target_id)
                prefix = f"[from {g.agent(caller).name} ({caller})]: " if caller else ""
                target.inject(prefix + text, from_agent_id=caller, reason="send")
                self._send(200, {"ok": True, "target": target.id})
                return

            if parsed.path == "/put":
                key = str(body.get("key", ""))
                value = str(body.get("value", ""))
                if_absent = bool(body.get("if_absent", False))
                final_key, created = g.put(key, value, if_absent=if_absent, author=caller)
                if not created:
                    self._send(
                        409,
                        {
                            "created": False,
                            "key": final_key,
                            "existing": g.get(final_key),
                        },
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
                g.agent(caller).watch(prefix, match=match)
                self._send(200, {"ok": True, "prefix": prefix, "match": match})
                return

            if parsed.path == "/unwatch":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                prefix = str(body.get("prefix", ""))
                g.agent(caller).unwatch(prefix)
                self._send(200, {"ok": True, "prefix": prefix})
                return

            if parsed.path == "/drop":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                idx = int(body["index"])
                g.agent(caller).drop(idx)
                self._send(200, {"ok": True})
                return

            if parsed.path == "/replace":
                if not caller:
                    self._send(400, {"error": "missing X-RLM-Agent-Id"})
                    return
                idx = int(body["index"])
                text = str(body.get("text", ""))
                g.agent(caller).replace(idx, text)
                self._send(200, {"ok": True})
                return

            if parsed.path.startswith("/tool/"):
                tool_name = parsed.path[len("/tool/") :]
                fn = flow.tools.get(tool_name)
                if fn is None:
                    self._send(404, {"error": f"unknown tool {tool_name!r}"})
                    return
                kwargs = body if isinstance(body, dict) else {}
                res = fn(**kwargs)
                if inspect.isawaitable(res):
                    fut = asyncio.run_coroutine_threadsafe(res, self.server.loop)
                    res = fut.result()
                self._send(200, {"result": res})
                return

            self._send(404, {"error": f"unknown endpoint {parsed.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})


def _resolve_agent(g: Graph, target: str):
    try:
        return g.agent(target)
    except KeyError:
        for a in g.agents():
            if a.name == target:
                return a
        raise KeyError(f"unknown agent {target!r}") from None


class Bridge:
    """Async context manager hosting the threaded stdlib HTTP bridge."""

    def __init__(self, graph: Graph, flow: Flow, *, host: str = "127.0.0.1") -> None:
        self.graph = graph
        self.flow = flow
        self.host = host
        self._server: _BridgeServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    async def __aenter__(self) -> Bridge:
        loop = asyncio.get_running_loop()
        self._server = _BridgeServer((self.host, 0), self.graph, self.flow, loop)
        port = self._server.server_address[1]
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        self.url = f"http://{connect_host}:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
