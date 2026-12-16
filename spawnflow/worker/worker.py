"""A worker offers slots and executes pushed assignments. It never selects agents."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

import httpx

from ..api.protocol import PROTOCOL_VERSION, build_harness, unpack
from ..graph import Message, uid
from ..guidance import resolve_guidance
from ..harness import BashHarness, ClaudeCodeHarness, CodexHarness, ShellHarness, TurnContext
from ..skills import Skill


class Worker:
    def __init__(
        self,
        server_url,
        harnesses,
        *,
        worker_id=None,
        concurrency=4,
        dynamic_harnesses=False,
        default_harness=None,
    ):
        self.server_url = server_url.rstrip("/")
        self.worker_id = worker_id or uid("w")
        self.concurrency = max(1, concurrency)
        self.harnesses = dict(harnesses)
        self.dynamic = dynamic_harnesses
        self.default = default_harness
        self._owned = {}

    def _harness(self, turn):
        name = turn["profile"]
        if name in self.harnesses:
            return self.harnesses[name]
        if self.dynamic:
            spec = turn["harness"]
            if isinstance(spec, dict) and "bash" in spec:
                key = (turn["run_id"], name)
                if key not in self._owned:
                    self._owned[key] = build_harness(spec)
                return self._owned[key]
            return build_harness(spec)
        if self.default is None:
            raise KeyError(f"no harness for {name!r}")
        return self.default

    async def _turn(self, turn, client, sync):
        url = f"{turn['url']}/leases/{turn['lease_id']}"

        def post(action, **data):
            return unpack(sync.post(f"{url}/{action}", json=data))

        async def heartbeat():
            while True:
                await asyncio.sleep(turn["ttl"] / 3)
                unpack(await client.post(f"{url}/heartbeat", json={}))

        def messages(items):
            return [Message.from_obj("", m) for m in items]

        beat = asyncio.create_task(heartbeat())
        try:
            if "guidance" not in turn:
                raise RuntimeError("Incompatible turn protocol; upgrade the Engine")
            harness = self._harness(turn)
            automatic = isinstance(harness, (BashHarness, ClaudeCodeHarness, CodexHarness)) or (
                isinstance(harness, ShellHarness) and harness._label in ("claude", "codex", "pi")
            )
            ctx = TurnContext(
                agent_id=turn["agent_id"],
                name=turn["name"],
                profile=turn["profile"],
                workdir=Path(turn["workdir"]),
                bin_dir=Path(turn["bin_dir"]),
                system=turn["system"],
                # Dynamic CLI launches have no profile. An explicit {} means "none".
                guidance=turn["guidance"] if turn["guidance"] is not None else resolve_guidance(),
                skills=tuple(
                    Skill(s["name"], s["description"], Path(s["path"]))
                    for s in turn.get("skills", ())
                ),
                meter=turn["meter"],
                messages=messages(turn["messages"]),
                meta=turn["meta"],
                parent_meta=turn["parent_meta"],
                env={
                    "SPAWNFLOW_URL": turn["url"],
                    "SPAWNFLOW_AGENT_ID": turn["agent_id"],
                    "SPAWNFLOW_GRAPH_DIR": turn["graph_dir"],
                    "SPAWNFLOW_WORKER_ID": self.worker_id,
                    "SPAWNFLOW_LEASE": turn["lease_id"],
                    "SPAWNFLOW_AUTO_CAPTURE": "1" if automatic else "0",
                },
                emit_tool_start=lambda cmd: post("event", kind="tool_start", data={"command": cmd}),
                record_node=lambda cmd, out, assistant="": post(
                    "node", command=cmd, output=out, assistant=assistant
                ),
                append_batch=lambda calls, assistant: post(
                    "node", calls=calls, assistant=assistant, gaps=ctx.batch_gaps
                ),
                set_meta=lambda **meta: post("meta", **meta),
                strip_reasoning=lambda: messages(post("strip_reasoning")["messages"]),
            )
            result = await harness.step(ctx)
            body = {**asdict(result), "usage": result.usage.as_dict()}
            unpack(await client.post(f"{url}/commit", json=body))
        except Exception as exc:  # noqa: BLE001 - propagate harness exceptions to the run
            with suppress(httpx.HTTPError):
                await client.post(f"{url}/error", json={"error": f"{type(exc).__name__}: {exc}"})
        finally:
            beat.cancel()
            await asyncio.gather(beat, return_exceptions=True)

    async def connect(self, path, config, *, headers=None, receive=None):
        """The same duplex channel carries worker assignments and session callbacks."""
        timeout = httpx.Timeout(120, read=None)
        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            async with client.stream(
                "POST", self.server_url + path, headers=headers, json=config, timeout=timeout
            ) as response:
                if not response.is_success:
                    await response.aread()
                    unpack(response)
                with httpx.Client(timeout=120, trust_env=False) as sync:
                    return await self._consume(response, client, sync, receive)

    async def _consume(self, response, client, sync, receive):
        tasks = {}
        worked = False
        try:
            async for line in response.aiter_lines():
                item = json.loads(line)
                kind = item["kind"]
                if kind == "end":
                    if item.get("error"):
                        raise RuntimeError(item["error"])
                    return worked
                if kind == "cancel":
                    if task := tasks.get(item["lease_id"]):
                        task.cancel()
                    continue
                if kind == "retire":
                    await self._retire(item["run_id"])
                    continue
                if kind == "turn":
                    worked = True
                    key, coro = item["lease_id"], self._turn(item, client, sync)
                else:
                    coro = receive(item, client)
                    if coro is None:
                        continue
                    key = item["request_id"]
                task = tasks[key] = asyncio.create_task(coro)
                task.add_done_callback(lambda t, k=key: tasks.pop(k, None))
            raise ConnectionError("Engine stream ended unexpectedly")
        finally:
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            await self._retire(None)

    async def _retire(self, run_id):
        for key in tuple(self._owned):
            if run_id is None or key[0] == run_id:
                await self._owned.pop(key).aclose()

    async def run_one(self, *, agent_id=None):
        return await self.connect("/workers", self._offer(once=True, agent_id=agent_id))

    def _offer(self, once=False, agent_id=None):
        return dict(
            protocol=PROTOCOL_VERSION,
            worker_id=self.worker_id,
            slots=1 if once else self.concurrency,
            profiles=["*"] if self.dynamic or self.default else sorted(self.harnesses),
            once=once,
            agent_id=agent_id,
        )

    async def serve_forever(self, *, token=None, poll_interval=None):
        headers = {"Authorization": f"Bearer {token}"} if token else None
        await self.connect("/workers", self._offer(), headers=headers)
