"""The only process that hosts an Engine, Uvicorn, and a shared local worker."""

import argparse
import asyncio
import json
import os
import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..client.daemon import write_state
from ..engine.engine import Engine
from ..worker import Worker
from .routes import routes


async def serve(host, port):
    token = os.environ.pop("SPAWNFLOW_ENGINE_TOKEN")
    instance = os.environ.pop("SPAWNFLOW_ENGINE_INSTANCE")
    state = Path(os.environ["SPAWNFLOW_DAEMON_HOME"]) / "daemon.json"
    sock = socket.create_server((host, port))
    url = f"http://{host}:{sock.getsockname()[1]}"
    capacity = max(1, int(os.environ.get("SPAWNFLOW_CAPACITY", "8")))
    loop = asyncio.get_running_loop()
    idle = None

    def withdraw():
        if state.exists() and json.loads(state.read_text()).get("instance_id") == instance:
            state.unlink(missing_ok=True)

    def shutdown():
        if not engine.graphs:
            server.should_exit = True

    def on_idle(delay=2):
        nonlocal idle
        if idle:
            idle.cancel()
        idle = loop.call_later(delay, shutdown)

    engine = Engine(url, capacity, on_idle)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(routes(engine, token, instance))

    @app.exception_handler(KeyError)
    @app.exception_handler(ValueError)
    @app.exception_handler(PermissionError)
    @app.exception_handler(RuntimeError)
    async def error(request, exc):
        status = {KeyError: 404, ValueError: 400, PermissionError: 403}.get(type(exc), 409)
        return JSONResponse({"error": str(exc), "type": type(exc).__name__}, status)

    class Service(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                on_idle(15)
                group.create_task(local_worker())
                write_state(
                    state, dict(url=url, pid=os.getpid(), token=token, instance_id=instance)
                )

        async def shutdown(self, sockets=None):
            # Uvicorn re-raises SIGTERM after shutdown. Withdraw before that,
            # and close streaming connections before it waits for them.
            withdraw()
            for owner in tuple(engine.graphs.values()):
                if owner.run:
                    owner.run.finish("Engine shutting down")
                owner.events.publish(None)
            for peer in tuple(engine.scheduler.workers):
                peer.send("end")
            await super().shutdown(sockets)

    server = Service(
        uvicorn.Config(
            app,
            access_log=False,
            timeout_graceful_shutdown=1,
            ws="none",
        )
    )

    async def local_worker():
        # A separate loop lets synchronous Harness callbacks use the HTTP API.
        worker = Worker(url, {}, concurrency=capacity, dynamic_harnesses=True)
        while not server.should_exit:
            try:
                await asyncio.to_thread(asyncio.run, worker.serve_forever(token=token))
            except Exception:
                if not server.should_exit:
                    raise

    try:
        async with asyncio.TaskGroup() as group:
            await server.serve(sockets=[sock])
    finally:
        for owner in engine.graphs.values():
            owner.close()
        sock.close()
        withdraw()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(serve(args.host, args.port))
