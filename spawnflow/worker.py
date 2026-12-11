"""HTTP `Worker` client: claims leased agents from `Server`, runs a `Harness`, commits `Node`s.

Works identically in-process (started by `Flow`) and standalone on remote cluster nodes
(`spawnflow worker --server http://...`).
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .graph.store import uid
from .graph.types import Message
from .harness.base import Harness, TurnContext


def _http_json(
    url: str,
    *,
    method: str = "POST",
    body: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 204:
                return 204, None
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, {"error": raw}


class Worker:
    """Stateless worker that claims agent turns from `Server` and executes them via `Harness`."""

    def __init__(
        self,
        server_url: str,
        harnesses: Mapping[str, Harness],
        *,
        worker_id: str | None = None,
        concurrency: int = 4,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.harnesses = dict(harnesses)
        self.worker_id = worker_id or uid("w")
        self.concurrency = max(1, int(concurrency))

    def _post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return _http_json(f"{self.server_url}{path}", method="POST", body=body)

    async def _post_async(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return await asyncio.to_thread(self._post, path, body)

    async def run_one(self, *, agent_id: str | None = None) -> bool:
        """Claim and execute a single agent turn. Returns True if work was claimed."""
        code, claim = await self._post_async(
            "/claim",
            {
                "worker_id": self.worker_id,
                "profiles": sorted(self.harnesses.keys()),
                "agent_id": agent_id,
            },
        )
        if code == 204 or not claim:
            return False
        if code >= 400:
            raise RuntimeError(f"worker claim failed ({code}): {claim}")

        lease_id = str(claim["lease_id"])
        profile = str(claim["profile"])
        harness = self.harnesses[profile]

        def _emit_tool_start(cmd: str) -> None:
            self._post(
                f"/leases/{lease_id}/event",
                {"kind": "tool_start", "data": {"command": cmd}},
            )

        def _record_node(cmd: str, output: str, assistant: str = "") -> None:
            self._post(
                f"/leases/{lease_id}/node",
                {"command": cmd, "output": output, "assistant": assistant},
            )

        def _set_meta(**kv: Any) -> None:
            self._post(f"/leases/{lease_id}/meta", kv)

        def _strip_reasoning() -> list[Message]:
            c, res = self._post(f"/leases/{lease_id}/strip_reasoning", {})
            if c == 200 and isinstance(res, dict):
                return [Message.from_obj("", m) for m in res.get("messages", [])]
            return []

        ctx = TurnContext(
            agent_id=str(claim["agent_id"]),
            name=str(claim["name"]),
            profile=profile,
            workdir=Path(str(claim["workdir"])),
            system=str(claim.get("system", "")),
            env={
                "SPAWNFLOW_URL": self.server_url,
                "SPAWNFLOW_AGENT_ID": str(claim["agent_id"]),
                "SPAWNFLOW_GRAPH_DIR": str(claim["graph_dir"]),
            },
            bin_dir=Path(str(claim["bin_dir"])),
            messages=[Message.from_obj("", m) for m in claim.get("messages", [])],
            meta=dict(claim.get("meta") or {}),
            parent_meta=dict(claim.get("parent_meta") or {}),
            meter=str(claim.get("meter", "")),
            emit_tool_start=_emit_tool_start,
            record_node=_record_node,
            set_meta=_set_meta,
            strip_reasoning=_strip_reasoning,
        )

        try:
            turn = await harness.step(ctx)
        except BaseException:
            # Always release lease cleanly on cancellation or failure
            try:
                self._post(f"/leases/{lease_id}/release", {})
            except Exception:  # noqa: BLE001
                pass
            raise

        c, res = await self._post_async(
            f"/leases/{lease_id}/commit",
            {
                "text": turn.text,
                "usage": turn.usage.as_dict(),
                "messages": list(turn.messages),
                "wants_idle": turn.wants_idle,
                "idle_reason": turn.idle_reason,
                "event_data": turn.event_data,
            },
        )
        if c >= 400:
            raise RuntimeError(f"worker commit failed ({c}): {res}")
        return True

    async def serve_forever(self, *, poll_interval: float = 0.25) -> None:
        """Continuously claim and execute turns from `Server` with up to `concurrency` tasks."""
        sem = asyncio.Semaphore(self.concurrency)
        in_flight: set[asyncio.Task[None]] = set()

        async def _slot() -> None:
            try:
                await self.run_one()
            finally:
                sem.release()

        try:
            while True:
                await sem.acquire()
                did_work = False
                try:
                    did_work = await self.run_one()
                finally:
                    sem.release()
                if not did_work:
                    await asyncio.sleep(poll_interval)
                else:
                    # Try saturating remaining concurrency slots immediately
                    while sem._value > 0:
                        await sem.acquire()
                        t = asyncio.create_task(_slot())
                        in_flight.add(t)
                        t.add_done_callback(in_flight.discard)
        finally:
            for t in in_flight:
                t.cancel()
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
