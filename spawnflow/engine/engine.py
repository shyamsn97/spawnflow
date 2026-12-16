"""Graph ownership and run lifecycle. All transitions use the service's event loop."""

from __future__ import annotations

import asyncio
import inspect
from collections import deque
from pathlib import Path
from secrets import token_urlsafe

from ..graph import Event, Graph, NodeState
from ..harness.bash import ensure_cli_shim
from . import execution, turns
from .events import Events, wire
from .hooks import Policies
from .scheduler import Lease, Peer, Scheduler


class Run:
    """A run drains ordered policy decisions only while it has work."""

    def __init__(self, owner: Attachment, session: Peer | None, config: dict):
        self.owner, self.session = owner, session
        self.id, self.graph, self.scheduler = owner.id, owner.graph, owner.engine.scheduler
        self.key = token_urlsafe()
        # Never use the run ID (sent to workers) as a controller capability.
        self.controller = token_urlsafe() if config.get("pin") else None
        self.executions = {}
        self.receipts = {}
        self.hook_receipts = {}
        self.snapshot_workdir = config.get("snapshot_workdir", True)
        self.external = config.get("external", False)
        self.limit = max(1, int(config.get("concurrency", 8)))
        self.ttl = max(1, float(config.get("ttl", 900)))
        self.profiles = config.get("profiles", {})
        self.default = config.get("default_harness")
        self.tools = config.get("tools", {})
        self.until = config.get("until", "done")
        self.policies = Policies(self, config.get("hooks", []))
        self.active: dict[str, Lease] = {}
        self.pending = deque()
        self.busy = self.closed = False
        self.error = None
        self.task = None

    def snapshot(self, profile, requested=None):
        """A narrower policy can disable capture, never re-enable it."""
        return (
            self.snapshot_workdir is not False
            and self.profiles.get(profile, {}).get("snapshot") is not False
            and requested is not False
        )

    def start(self):
        if self.session:
            self.session.send("ready", run_id=self.key, cursor=self.graph._seq)
            if self.session.capacity:
                self.scheduler.workers.add(self.session)
        self.defer(lambda: self.policies.invoke("start", self.graph))
        for agent in self.graph.agents(state=NodeState.RUNNING):
            self.scheduler.enqueue(self, agent)

    def defer(self, item):
        self.pending.append(item)
        self.wake()

    def wake(self):
        if not self.busy and not self.closed:
            self.busy = True
            self.task = asyncio.create_task(self._drain())

    async def _drain(self):
        try:
            while self.pending and not self.closed:
                item = self.pending.popleft()
                if isinstance(item, Event):
                    await self._event(item)
                elif inspect.isawaitable(result := item()):
                    await result
            self.busy = False
            if not self.closed:
                self.scheduler.dispatch()
                if (
                    self.session
                    and not self.external
                    and not self.active
                    and self not in self.scheduler.ready
                ):
                    self.finish()
        except Exception as exc:  # noqa: BLE001 - report failures to this run's client
            self.finish(f"{type(exc).__name__}: {exc}")

    async def _event(self, event):
        await self.policies.invoke("after_event", event)
        if event.agent_id and event.kind in ("spawn", "fork", "message", "step", "state"):
            self.scheduler.enqueue(self, self.graph.agent(event.agent_id))
        if not self.session or self.external:
            return
        self.session.send("event", event=wire(event))
        if self.until == "predicate":
            pause = await self.session.ask("predicate", event=wire(event))
        else:
            pause = not event.ephemeral and (
                (self.until == "step" and event.kind == "step")
                or (
                    self.until == "idle" and event.kind == "state" and event.data["state"] == "IDLE"
                )
            )
        if pause:
            self.finish()

    def assign(self, lease):
        self.defer(lambda: self._prepare(lease))

    async def _prepare(self, lease):
        a = lease.agent
        if a.profile not in self.profiles and self.profiles and not a.meta.get("harness"):
            raise ValueError(f"unknown profile {a.profile!r}")
        await self.policies.invoke("before_step", a)
        if self.active.get(a.id) is not lease:
            return
        if a.state != NodeState.RUNNING or a.meta.get("host_owned"):
            self.scheduler.release(lease)
            return
        lease.base = len(a.head.message_shas)
        lease.injections = self.graph._inject_count.get(a.id, 0)
        self.graph._emit("step_start", agent_id=a.id, ephemeral=True)
        lease.peer.send("turn", **turns.assignment(lease))

    async def tool(self, name, body, caller):
        if self.session and name in self.tools:
            return await self.session.ask("tool", name=name, body=body, caller=caller)
        if name != "llm_query":
            raise KeyError(name)
        from ..query import direct_llm_query

        text, usage = await asyncio.to_thread(direct_llm_query, **body)
        if not self.closed:
            self.graph.add_usage(usage, caller)
        return text

    def stop(self, agent, reason, subtree):
        for a in agent.subtree() if subtree else [agent]:
            if lease := self.active.get(a.id):
                self.scheduler.release(lease, cancel=True)
            if a.state == NodeState.RUNNING:
                a.set_idle(reason=reason)
        self.wake()

    def finish(self, error=None):
        if self.closed:
            return
        self.closed, self.error = True, error
        self.scheduler.ready.pop(self, None)
        self.policies.close()
        execution.interrupt(self)
        if self.controller:
            from . import capture

            capture.interrupt(self)
            self.controller = None
            for agent in self.graph.agents(state=NodeState.RUNNING):
                if agent.meta.get("host_owned"):
                    agent.set_idle(reason="host detached")
        for lease in list(self.active.values()):
            self.scheduler.release(lease, cancel=True)
        if self.task and self.task is not asyncio.current_task():
            self.task.cancel()
        if self.session:
            self.scheduler.workers.discard(self.session)
            self.session.send("end", error=error, cursor=self.graph._seq)
        if any("bash" in (p.get("harness") or {}) for p in self.profiles.values()):
            for peer in self.scheduler.workers:
                if peer.scope is None:
                    peer.send("retire", run_id=self.key)
        self.scheduler.dispatch()


class Attachment:
    def __init__(self, engine, path):
        self.engine = engine
        self.id = token_urlsafe()
        self.url = f"{engine.url}/graphs/{self.id}"
        self.graph = Graph.open(path)
        self.graph.acquire_writer()
        try:
            execution.recover(self.graph)
            turns.recover(self.graph)
            self.bin_dir = ensure_cli_shim(path / ".bin")
        except BaseException:
            self.graph.release_writer()
            raise
        self.graph._event_listener = self.on_event
        self.events = Events(self.graph)
        self.refs = {}
        self.run: Run | None = None
        self.pin = None

    def pin_controller(self, config):
        workspace = Path(config["workdir"]).resolve() if config.get("workdir") else None
        if workspace and (not workspace.is_dir() or workspace.is_relative_to(self.graph.dir)):
            raise ValueError("controller workspace must be a directory outside the graph")
        roots = [
            a
            for a in self.graph.agents()
            if a.parent_id is None and a.meta.get("external_controller")
        ]
        if len(roots) > 1:
            raise ValueError("ambiguous external controller")
        if self.run and not self.run.closed and not self.pin:
            raise RuntimeError("graph already has an active run")
        if roots:
            root = roots[0]
            if not root.meta.get("host_owned") or (workspace and root.workdir != workspace):
                raise ValueError(f"controller belongs to workspace {root.workdir}")
        else:
            root = self.graph.spawn(
                "root",
                "External session",
                name="root",
                workdir=workspace,
                meta={"host_owned": True, "external_controller": True, "capture_scope": "explicit"},
                snapshot_workdir=config.get("snapshot_workdir", True),
            )
            root.set_idle(reason="external_root")
        if self.pin:
            if self.run.closed:
                raise RuntimeError("pinned run ended; use down before reconnecting")
            if self.run.snapshot_workdir != config.get("snapshot_workdir", True):
                raise ValueError("snapshot policy already pinned; use down before changing it")
        else:
            self.start(None, config)
            self.pin = root.id
        return {**self.describe(), "controller": self.run.controller}

    def on_event(self, event):
        self.events.publish(event)
        if self.run and not self.run.closed:
            self.run.defer(event)

    def start(self, session, config):
        if self.run and not self.run.closed:
            raise RuntimeError("graph already has an active run")
        run = Run(self, session, config)
        self.run = run
        if session:
            self.refs[session.id].cancel()
        run.start()
        return run

    def lease(self, key, action, body):
        lease = self.engine.scheduler.leases.get(key)
        if not lease or lease.run is not self.run:
            if action == "commit":
                return turns.receipt(self.graph, key)
            raise RuntimeError("stale lease")
        lease.check()
        return turns.apply(lease, action, body)

    def describe(self):
        return dict(
            graph_id=self.id, graph_dir=str(self.graph.dir), url=self.url, root_agent_id=self.pin
        )

    def close(self):
        if self.run:
            self.run.finish()
        for peer in tuple(self.engine.scheduler.workers):
            if peer.scope == self.id:
                peer.send("end")
        self.events.publish(None)
        self.graph._event_listener = None
        self.graph.release_writer()


class Engine:
    def __init__(self, url, capacity, on_idle):
        self.url = url
        self.scheduler = Scheduler(capacity)
        self.graphs: dict[str, Attachment] = {}
        self.paths = {}
        self.on_idle = on_idle

    def attach(self, config):
        path = Path(config["path"]).resolve()
        owner = self.paths.get(path)
        if not owner:
            owner = Attachment(self, path)
            self.paths[path] = self.graphs[owner.id] = owner
        if config.get("pin"):
            try:
                return owner.pin_controller(config)
            except BaseException:
                if not owner.refs and not owner.pin:
                    self._close(owner)
                raise
        ref = token_urlsafe()
        owner.refs[ref] = asyncio.get_running_loop().call_later(30, self.release, owner, ref)
        return {**owner.describe(), "ref": ref}

    def release(self, owner, ref):
        if ref is None:
            if not owner.pin:
                return False
        else:
            timer = owner.refs.pop(ref, None)
            if not timer:
                return False
            timer.cancel()
        run = owner.run
        if run and (run.session.id if run.session else None) == ref:
            run.finish()
            owner.run = None
        if ref is None:
            owner.pin = None
        if not owner.refs and not owner.pin:
            self._close(owner)
        return True

    def _close(self, owner):
        owner.close()
        del self.graphs[owner.id], self.paths[owner.graph.dir]
        if not self.graphs:
            self.on_idle()
