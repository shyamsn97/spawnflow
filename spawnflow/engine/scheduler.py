"""One ready ring and one set of outstanding assignments across all graphs."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_urlsafe
from typing import TYPE_CHECKING, Any

from ..graph import Agent, NodeState

if TYPE_CHECKING:
    from .engine import Run


@dataclass(eq=False)
class Peer:
    """A connected worker or SDK session. Its caller owns the transport."""

    id: str
    capacity: int = 0
    profiles: set[str] = field(default_factory=set)
    scope: str | None = None
    active: int = 0
    once: bool = False
    target: str | None = None
    out: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(1024))
    pending: dict[str, asyncio.Future] = field(default_factory=dict)

    def send(self, kind: str, **data: Any) -> None:
        if self.out.full():
            # An unresponsive control channel must not block other sessions.
            self.out.get_nowait()
            self.out.put_nowait({"kind": "end", "error": "session queue overflow"})
            if kind not in {"cancel", "retire", "end"}:
                raise ConnectionError("session queue overflow")
            return
        self.out.put_nowait({"kind": kind, **data})

    async def ask(self, kind: str, **data: Any) -> Any:
        key = token_urlsafe()
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            self.send(kind, request_id=key, **data)
            return await asyncio.wait_for(future, 900)
        finally:
            self.pending.pop(key, None)

    def disconnect(self) -> None:
        for future in self.pending.values():
            if not future.done():
                future.set_exception(ConnectionError("session disconnected"))


@dataclass
class Lease:
    run: Run
    agent: Agent
    peer: Peer
    base: int = 0
    injections: int = 0
    id: str = field(default_factory=token_urlsafe)
    timer: asyncio.TimerHandle | None = None
    idle: bool = False
    done: bool = False
    recorded: bool = False
    marker: Path | None = None

    def check(self) -> None:
        if self.timer and self.timer.when() <= asyncio.get_running_loop().time():
            self.run.scheduler.lost(self, "expired")
            raise RuntimeError("expired lease")


class Scheduler:
    """All state transitions here are synchronous on the Engine event loop."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.workers: set[Peer] = set()
        self.ready: OrderedDict[Run, dict[str, Agent]] = OrderedDict()
        self.leases: dict[str, Lease] = {}

    def enqueue(self, run: Run, agent: Agent) -> None:
        if (
            agent.state == NodeState.RUNNING
            and not agent.meta.get("host_owned")
            and agent.id not in run.active
        ):
            self.ready.setdefault(run, {})[agent.id] = agent
        elif run in self.ready:
            self.ready[run].pop(agent.id, None)
            if not self.ready[run]:
                self.ready.pop(run)

    def _match(self, run: Run, agent: Agent) -> Peer | None:
        profile = run.profiles.get(agent.profile, {})
        if limit := profile.get("concurrency"):
            if sum(x.agent.profile == agent.profile for x in run.active.values()) >= limit:
                return None
        for peer in self.workers:
            if peer.active >= peer.capacity or peer.target not in (None, agent.id):
                continue
            if profile.get("client"):
                if peer is run.session:
                    return peer
            elif run.external:
                if peer.scope == run.id and (
                    agent.profile in peer.profiles or "*" in peer.profiles
                ):
                    return peer
            elif peer.scope is None:
                return peer
        return None

    def dispatch(self) -> None:
        # One assignment per graph per revolution; stop when no slot fits.
        while self.ready and len(self.leases) < self.capacity:
            for run in tuple(self.ready):
                queue = self.ready[run]
                if run.busy or len(run.active) >= run.limit:
                    continue
                for aid, agent in tuple(queue.items()):
                    if agent.state != NodeState.RUNNING or agent.meta.get("host_owned"):
                        del queue[aid]
                        continue
                    peer = self._match(run, agent)
                    if peer is None:
                        continue
                    del queue[aid]
                    self.ready.move_to_end(run)
                    lease = Lease(run, agent, peer)
                    peer.active += 1
                    run.active[aid] = lease
                    self.leases[lease.id] = lease
                    self.renew(lease)
                    run.assign(lease)
                    break
                else:
                    if not queue:
                        self.ready.pop(run)
                    continue
                if not queue:
                    self.ready.pop(run, None)
                break
            else:
                break

    def renew(self, lease: Lease) -> None:
        if lease.timer:
            lease.timer.cancel()
        lease.timer = asyncio.get_running_loop().call_later(
            lease.run.ttl, self.lost, lease, "expired"
        )

    def release(self, lease: Lease, *, cancel: bool = False, error: str | None = None) -> None:
        if not self.leases.pop(lease.id, None):
            return
        if lease.timer:
            lease.timer.cancel()
        lease.run.active.pop(lease.agent.id)
        lease.run.executions.pop(lease.agent.id, None)
        lease.run.receipts.pop(lease.id, None)
        lease.peer.active -= 1
        if lease.marker:
            lease.marker.unlink(missing_ok=True)
        if cancel:
            lease.peer.send("cancel", lease_id=lease.id)
        if lease.peer.once:
            self.workers.discard(lease.peer)
            lease.peer.send("end", error=error)

    def lost(self, lease: Lease, reason: str) -> None:
        if lease.id not in self.leases:
            return
        if lease.agent.state == NodeState.RUNNING:
            lease.agent.set_idle(reason=f"turn {lease.id} {reason}; verify before resuming")
        self.release(lease, cancel=True)
        # Never silently repeat a shell command or a paid tool invocation.
        lease.run.finish(f"turn {lease.id} {reason}; check side effects before resuming")

    def disconnect(self, peer: Peer) -> None:
        self.workers.discard(peer)
        peer.disconnect()
        for lease in list(self.leases.values()):
            if lease.peer is peer:
                self.lost(lease, "lost its worker")
        self.dispatch()
