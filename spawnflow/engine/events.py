"""The Engine loop owns all queues. No reader may block a graph writer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from ..graph import Event, Graph


def wire(event: Event) -> dict[str, Any]:
    return {**event.as_dict(), "ephemeral": event.ephemeral}


class Events:
    def __init__(self, graph: Graph):
        self.graph = graph
        self.readers: set[asyncio.Queue[Event | None]] = set()

    def publish(self, event: Event | None) -> None:
        for queue in tuple(self.readers):
            if queue.full():
                # Disconnect lagging readers; durable events are replayable.
                self.readers.remove(queue)
                queue.get_nowait()
                queue.put_nowait(None)
            else:
                queue.put_nowait(event)

    async def follow(self, since: int) -> AsyncIterator[Event]:
        queue: asyncio.Queue[Event | None] = asyncio.Queue(256)
        self.readers.add(queue)
        try:
            for event in await asyncio.to_thread(self.graph.events, after_seq=since):
                yield event
                since = event.seq
            while (event := await queue.get()) is not None:
                if event.ephemeral or event.seq > since:
                    yield event
                    if not event.ephemeral:
                        since = event.seq
        finally:
            self.readers.discard(queue)
