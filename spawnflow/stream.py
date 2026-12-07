"""Internal live state for one `Flow.stream(g)` call."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

from .graph import Event, Graph


class Stream:
    """One `Graph` being streamed: pure live bookkeeping (never calls `Flow`)."""

    def __init__(self, g: Graph, hooks: list[Any]) -> None:
        self.g = g
        self.hooks = hooks
        self.started_hooks: list[Any] = []
        self.loop = asyncio.get_running_loop()
        self.started_at = time.monotonic()
        self.tasks: dict[str, asyncio.Task[Any]] = {}
        self.timers: list[asyncio.TimerHandle] = []
        self.due: deque[Callable[[], Any]] = deque()
        self._landed: deque[Event] = deque()
        self._changed = asyncio.Condition()
        self._version = 0
        self._seen = 0
        self._notifying: set[asyncio.Task[None]] = set()
        self._closed = False

    @property
    def landed(self) -> bool:
        return bool(self._landed)

    def push(self, event: Event) -> None:
        """Queue an event for delivery and wake the driver loop (thread-safe)."""
        self._landed.append(event)
        self.wake()

    def drain(self) -> Iterator[Event]:
        while self._landed:
            yield self._landed.popleft()

    def mark_seen(self) -> None:
        self._seen = self._version

    def reap(self) -> None:
        """Remove completed step tasks; re-raise any unexpected failure."""
        for aid, task in list(self.tasks.items()):
            if task.done():
                del self.tasks[aid]
                if not task.cancelled() and (err := task.exception()) is not None:
                    raise err

    async def cancel(self, agent_ids: list[str]) -> None:
        tasks = [self.tasks.pop(i) for i in dict.fromkeys(agent_ids) if i in self.tasks]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def call_later(self, delay: float, fn: Callable[[], Any]) -> None:
        def _fire() -> None:
            if not self._closed:
                self.due.append(fn)
                self.wake()

        handle = self.loop.call_later(max(0.0, float(delay)), _fire)
        self.timers.append(handle)

    def elapsed(self) -> float:
        return time.monotonic() - self.started_at

    def wake(self) -> None:
        """Notify the stream that something changed (safe from any thread)."""
        try:
            here = asyncio.get_running_loop()
        except RuntimeError:
            here = None
        if here is self.loop:
            self._notify()
        else:
            self.loop.call_soon_threadsafe(self._notify)

    async def wait_for_change(self) -> None:
        await self.wait_for(lambda: self._version != self._seen)

    async def wait_for(self, predicate: Callable[[], bool]) -> None:
        async with self._changed:
            await self._changed.wait_for(predicate)

    def close_timers(self) -> None:
        self._closed = True
        for t in self.timers:
            t.cancel()
        self.timers.clear()

    def _notify(self) -> None:
        self._version += 1
        task = self.loop.create_task(self._broadcast())
        self._notifying.add(task)
        task.add_done_callback(self._notifying.discard)

    async def _broadcast(self) -> None:
        async with self._changed:
            self._changed.notify_all()
