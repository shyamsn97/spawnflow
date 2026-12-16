"""HTTP adapters. Graph state is mutated only on the Engine event loop."""

import asyncio
import json
import os
import secrets

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..engine import commands
from ..engine.events import wire
from ..engine.scheduler import Peer
from .protocol import PROTOCOL_VERSION


def stream(engine, peer, owner=None):
    async def messages():
        try:
            while True:
                item = await peer.out.get()
                yield json.dumps(item) + "\n"
                if item["kind"] == "end":
                    return
        finally:
            if owner and peer.id in owner.refs:
                # A normal client releases after its consumers drain. Disconnects
                # cannot strand a writer, even if the caller never sends DELETE.
                if owner.run and owner.run.session is peer and not owner.run.closed:
                    engine.release(owner, peer.id)
                else:
                    owner.refs[peer.id] = asyncio.get_running_loop().call_later(
                        30, engine.release, owner, peer.id
                    )
            engine.scheduler.disconnect(peer)

    return StreamingResponse(messages(), media_type="application/x-ndjson")


def routes(engine, token, instance):
    api = APIRouter()
    scoped = APIRouter(prefix="/graphs/{gid}")
    scheduler = engine.scheduler

    def admin(request):
        if not secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            raise HTTPException(403, "Engine credential required")

    @api.get("/health")
    async def health():
        return dict(
            ok=True,
            instance_id=instance,
            protocol=PROTOCOL_VERSION,
            pid=os.getpid(),
            graphs=len(engine.graphs),
            workers=len(scheduler.workers),
            active=len(scheduler.leases),
            capacity=scheduler.capacity,
        )

    @api.get("/graphs")
    async def graphs(request: Request):
        admin(request)
        return {"graphs": [g.describe() for g in engine.graphs.values()]}

    @api.post("/graphs")
    async def attach(request: Request, body: dict):
        admin(request)
        return engine.attach(body)

    @api.delete("/graphs/{gid}")
    async def detach(request: Request, gid: str, ref: str = "", pin: bool = False):
        admin(request)
        if not engine.release(engine.graphs[gid], None if pin else ref):
            raise KeyError("unknown attachment")
        return {"ok": True}

    @scoped.post("/run")
    async def start(request: Request, gid: str, body: dict):
        admin(request)
        owner = engine.graphs[gid]
        if body["ref"] not in owner.refs:
            raise KeyError("expired attachment")
        peer = Peer(body["ref"], scope=gid, capacity=body.get("slots", 0))
        owner.start(peer, body)
        return stream(engine, peer, owner)

    @scoped.post("/rpc")
    async def rpc(request: Request, gid: str, body: dict):
        admin(request)
        owner = engine.graphs[gid]
        if body["ref"] not in owner.refs:
            raise RuntimeError("expired session")
        return await commands.operation(owner, body["op"], body["body"])

    @scoped.post("/hooks")
    async def hooks(request: Request, gid: str, body: dict):
        admin(request)
        run = engine.graphs[gid].run
        if not run or run.key != body["run_id"] or run.closed:
            raise RuntimeError("stale run")
        run.policies.update(body["index"], body["spec"])
        return {"ok": True}

    @scoped.post("/stop")
    async def stop(request: Request, gid: str, body: dict):
        admin(request)
        run = engine.graphs[gid].run
        if not run or run.key != body["run_id"]:
            raise RuntimeError("stale run")
        if agent := body.get("agent"):
            run.stop(run.graph.agent(agent), body["reason"], body["subtree"])
        else:
            run.finish()
        return {"ok": True}

    @scoped.post("/reply/{key}")
    async def reply(request: Request, gid: str, key: str, body: dict):
        admin(request)
        run = engine.graphs[gid].run
        if not run or not run.session:
            raise RuntimeError("expired session")
        future = run.session.pending.pop(key)
        if not future.done():
            if "error" in body:
                future.set_exception(RuntimeError(body["error"]))
            else:
                future.set_result(body.get("result"))
        return {"ok": True}

    @api.post("/workers")
    @scoped.post("/workers")
    async def worker(request: Request, body: dict, gid: str | None = None):
        if gid is None:
            admin(request)
        elif gid not in engine.graphs:
            raise KeyError("unknown graph")
        if body.get("protocol") != PROTOCOL_VERSION:
            raise ValueError("Incompatible worker protocol; upgrade the worker to match the Engine")
        peer = Peer(
            body["worker_id"],
            body["slots"],
            set(body["profiles"]),
            gid,
            once=body.get("once", False),
            target=body.get("agent_id"),
        )
        scheduler.workers.add(peer)
        scheduler.dispatch()
        if peer.once and not peer.active:
            scheduler.workers.remove(peer)
            peer.send("end")
        return stream(engine, peer)

    @scoped.post("/leases/{key}/{action}")
    async def lease(gid: str, key: str, action: str, body: dict):
        return engine.graphs[gid].lease(key, action, body)

    @scoped.get("/events")
    async def events(gid: str, since: int = 0):
        source = engine.graphs[gid].events

        async def follow():
            async for event in source.follow(since):
                yield f"data: {json.dumps(wire(event))}\n\n"

        return StreamingResponse(follow(), media_type="text/event-stream")

    @scoped.get("/{action}")
    async def query(request: Request, gid: str, action: str):
        owner = engine.graphs[gid]
        caller = request.headers.get("X-RLM-Agent-Id")
        replies = action == "status" and request.query_params.get("messages") == "1"
        if replies and (
            not owner.run
            or owner.run.closed
            or not (
                request.headers.get("X-Spawnflow-Lease")
                or request.headers.get("X-Spawnflow-Controller")
            )
        ):
            raise PermissionError("active controller or lease required for replies")
        if owner.run and (action == "list" or replies):
            # Listing marks entries as seen; replies contain agent messages.
            commands.authorize(
                owner.run,
                caller,
                request.headers.get("X-Spawnflow-Lease"),
                request.headers.get("X-Spawnflow-Controller"),
            )
        return commands.query(owner, action, caller, request.query_params)

    @scoped.post("/{action:path}")
    async def command(request: Request, gid: str, action: str, body: dict):
        run = engine.graphs[gid].run
        if not run or run.closed:
            raise RuntimeError("no active run")
        result = await commands.command(
            run,
            action,
            request.headers.get("X-RLM-Agent-Id"),
            body,
            request.headers.get("X-Spawnflow-Lease"),
            request.headers.get("X-Spawnflow-Controller"),
        )
        return JSONResponse(result, 409 if result.get("created") is False else 200)

    api.include_router(scoped)
    return api
