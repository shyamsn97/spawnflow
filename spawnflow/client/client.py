"""One graph attachment, its event stream, and its Python capabilities."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar

import httpx

from ..api.protocol import unpack
from ..graph import Event, Graph
from ..hooks import Stop
from ..worker import Worker
from .daemon import ensure_engine

current_graph: ContextVar[Graph | None] = ContextVar("current_graph", default=None)


def tool_info(fn):
    sig = inspect.signature(fn)
    public = [v for k, v in sig.parameters.items() if k != "_caller"]
    return dict(signature=str(sig.replace(parameters=public)), doc=inspect.getdoc(fn) or "")


class Stream:
    def __init__(self, g, hooks, *, flow=None, until=None):
        self.g, self.hooks, self.flow, self.until = g, hooks, flow, until
        self.loop = asyncio.get_running_loop()
        self.started_at = time.monotonic()
        self.events = asyncio.Queue()
        self.changed = asyncio.Event()
        self.timers = set()
        self.ready = self.loop.create_future()
        self.started_hooks = []
        self.tools = flow.tools if flow else {"llm_query": self._query}

    def attach(self, host, port=0):
        if self.g.store.readonly:
            raise PermissionError("cannot run a read-only graph")
        if self.g._call is not None:
            raise RuntimeError("graph already bound")
        engine = ensure_engine(host=host, port=port)
        self.headers = {"Authorization": f"Bearer {engine['token']}"}
        self.http = httpx.Client(headers=self.headers, timeout=120, trust_env=False)
        try:
            meta = unpack(self.http.post(engine["url"] + "/graphs", json={"path": self.g.id}))
            self.url, self.ref = meta["url"], meta["ref"]
            self.g.bind(self._rpc)
        except BaseException:
            self.http.close()
            raise

    def _rpc(self, op, body):
        # A synchronous launch cannot block the loop that must answer its own
        # Python approval request. Built-in launch policies live in the Engine.
        if (op == "fork" or (op == "spawn" and body.get("parent"))) and any(
            "before_launch" in spec.get("methods", ()) for spec in self.hook_specs if spec
        ):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is self.loop:
                raise RuntimeError(
                    "Use await asyncio.to_thread(...) for a launch with a Python before_launch hook"
                )
        return unpack(self.http.post(self.url + "/rpc", json=dict(ref=self.ref, op=op, body=body)))

    def detach(self):
        try:
            response = self.http.delete(self.url, params={"ref": self.ref})
            if response.status_code != 404:
                unpack(response)
            self.g.unbind()
        finally:
            self.http.close()

    def stop(self, **body):
        unpack(self.http.post(self.url + "/stop", json={"run_id": self.ready.result(), **body}))

    def update_hook(self, index, spec):
        unpack(
            self.http.post(
                self.url + "/hooks", json=dict(run_id=self.ready.result(), index=index, spec=spec)
            )
        )
        self.hook_specs[index : index + 1] = [spec]

    @asynccontextmanager
    async def connected(self, host, config, harnesses):
        attach = asyncio.create_task(asyncio.to_thread(self.attach, host))
        try:
            await asyncio.shield(attach)
        except asyncio.CancelledError:
            await attach
            self.detach()
            raise
        reader = asyncio.create_task(self.listen(config, harnesses))
        try:
            await self.ready
            yield
            await reader
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            try:
                await self.cleanup()
            finally:
                self.detach()

    async def listen(self, config, harnesses):
        current_graph.set(self.g)
        self.hook_specs = config.get("hooks", [])
        try:
            config.update(ref=self.ref, tools={k: tool_info(fn) for k, fn in self.tools.items()})
            worker = Worker(self.url, harnesses, worker_id=self.ref)
            await worker.connect("/run", config, headers=self.headers, receive=self.receive)
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            else:
                raise
        finally:
            self.events.put_nowait(None)
            self.wake()

    def receive(self, item, client):
        if item["kind"] == "ready":
            self.ready.set_result(item["run_id"])
        elif item["kind"] == "event":
            self.events.put_nowait(Event(**item["event"]))
            self.wake()
        else:
            return self.reply(item, client)

    async def reply(self, item, client):
        try:
            content = json.dumps({"result": await self.invoke(item)}, allow_nan=False)
        except Exception as exc:  # noqa: BLE001 - propagate arbitrary Python callback failures
            content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        await client.post(
            self.url + "/reply/" + item["request_id"],
            headers={**self.headers, "Content-Type": "application/json"},
            content=content,
        )

    async def invoke(self, item):
        kind = item["kind"]
        if kind == "tool":
            fn = self.tools[item["name"]]
            kwargs = item["body"]
            if "_caller" in inspect.signature(fn).parameters:
                kwargs["_caller"] = item["caller"]
            if inspect.iscoroutinefunction(fn):
                return await fn(**kwargs)
            result = await asyncio.to_thread(fn, **kwargs)
        elif kind == "predicate":
            result = self.until(Event(**item["event"]))
        else:
            hook = self.hooks[item["index"]]
            if hook is None:
                return None
            method = item["method"]
            if method == "start":
                self.started_hooks.append(hook)
                if not hasattr(hook, "start"):
                    return None
                args = (self.g,)
            elif method == "after_event":
                args = (Event(**item["event"]),)
            else:
                args = (self.g.agent(item["agent"]), *item["args"])
            result = getattr(hook, method)(self.flow, *args)
        if inspect.isawaitable(result):
            result = await result
        return {"stop": result.reason} if isinstance(result, Stop) else result

    def _query(self, prompt, *, model=None, system="", _caller=None):
        from ..query import direct_llm_query

        text, usage = direct_llm_query(prompt, model=model, system=system)
        self.g.add_usage(usage, _caller)
        return text

    def elapsed(self):
        return time.monotonic() - self.started_at

    def wake(self):
        self.loop.call_soon_threadsafe(self.changed.set)

    async def wait_for(self, predicate):
        while not predicate():
            self.changed.clear()
            await self.changed.wait()

    def call_later(self, delay, fn):
        def fire():
            self.timers.discard(handle)
            if inspect.isawaitable(result := fn()):
                self.loop.create_task(result)

        handle = self.loop.call_later(delay, fire)
        self.timers.add(handle)

    async def cleanup(self):
        for timer in self.timers:
            timer.cancel()
        for hook in self.started_hooks:
            if (end := getattr(hook, "end", None)) and inspect.isawaitable(
                result := end(self.flow, self.g)
            ):
                await result
