"""Compatibility handle for an externally worked graph on the shared Engine."""

import asyncio
import threading
from concurrent.futures import Future

from .client.client import Stream


class Server:
    def __init__(self, graph, *, host="127.0.0.1", port=0, lease_ttl=900, flow=None, loop=None):
        self.graph, self.host, self.port = graph, host, port
        self.ttl, self.flow = lease_ttl, flow
        self._thread = None

    async def _listen(self, ready):
        session = self._session = Stream(self.graph, [], flow=self.flow)
        session.attach(self.host, self.port)
        try:
            self.url = session.url
            task = asyncio.create_task(session.listen({"external": True, "ttl": self.ttl}, {}))
            await session.ready
            ready.set_result(None)
            await task
        finally:
            session.detach()

    def start(self):
        if self._thread:
            return self
        ready = Future()

        def connect():
            try:
                asyncio.run(self._listen(ready))
            except Exception as exc:
                if ready.done():
                    raise
                ready.set_exception(exc)

        # Only the SDK connection lives here. Blocking callers can still receive
        # Python tool requests while they wait for an external worker.
        self._thread = threading.Thread(target=connect, daemon=True)
        self._thread.start()
        ready.result(timeout=30)
        return self

    def close(self):
        if self._thread and self._thread.is_alive():
            self._session.stop()
            self._thread.join(timeout=10)
        self._thread = None

    __enter__ = start

    def __exit__(self, *_):
        self.close()
