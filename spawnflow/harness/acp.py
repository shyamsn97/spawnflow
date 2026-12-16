"""Universal Agent Client Protocol (ACP) harness over stdio JSON-RPC 2.0."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..guidance import render_prompt
from .base import TurnContext, TurnResult, _build_env, _kill_group, _pending_task


@dataclass
class ACPHarness:
    """Universal Agent Client Protocol (ACP) harness over stdio JSON-RPC 2.0.

    Works with any ACP-compatible agent binary (e.g. `claude-code-acp`, `codex-acp`,
    `gemini --acp`, `goose acp`, `opencode acp`), streaming tool calls into graph `Node`s.
    """

    cmd: Sequence[str]
    env_extra: dict[str, str] = field(default_factory=dict)
    timeout: float = 600.0
    protocol_version: int = 1

    async def step(self, ctx: TurnContext) -> TurnResult:
        # Each subprocess opens a new ACP session, even on a graph wake-up.
        prompt = render_prompt(
            _pending_task(ctx),
            ctx.system,
            ctx.guidance,
            ctx.skills,
            kind="acp",
            workdir=ctx.workdir,
        ).prompt

        proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            cwd=str(ctx.workdir),
            env=_build_env(ctx.env, ctx.bin_dir, self.env_extra),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            limit=16 * 1024 * 1024,
        )
        assert proc.stdin is not None and proc.stdout is not None
        req_id = 0
        chunks: list[str] = []
        pending_tools: dict[str, str] = {}

        async def _send(msg: dict[str, Any]) -> None:
            proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            await proc.stdin.drain()

        async def _rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
            nonlocal req_id
            req_id += 1
            my_id = req_id
            await _send({"jsonrpc": "2.0", "id": my_id, "method": method, "params": params})
            while True:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=self.timeout)
                if not raw:
                    raise RuntimeError(f"ACP process closed before answering {method}")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" not in msg and msg.get("method") == "session/update":
                    upd = (msg.get("params") or {}).get("update") or {}
                    utype = upd.get("sessionUpdate")
                    if utype == "tool_call":
                        tid = str(upd.get("toolCallId") or "")
                        title = str(upd.get("title") or upd.get("kind") or "tool")
                        pending_tools[tid] = title
                        ctx.emit_tool_start(title)
                    elif utype == "tool_call_update" and upd.get("status") in (
                        "completed",
                        "failed",
                    ):
                        tid = str(upd.get("toolCallId") or "")
                        title = pending_tools.pop(tid, str(upd.get("title") or "tool"))
                        out_raw = upd.get("rawOutput") or upd.get("content") or upd.get("status")
                        out = out_raw if isinstance(out_raw, str) else json.dumps(out_raw)
                        ctx.record_node(title, out, "")
                    else:
                        content = upd.get("content")
                        if isinstance(content, dict) and content.get("type") == "text":
                            chunks.append(str(content.get("text") or ""))
                    continue
                if "id" in msg and "method" in msg:
                    srv_id = msg["id"]
                    if msg["method"] == "session/request_permission":
                        opts = (msg.get("params") or {}).get("options") or []
                        chosen = next(
                            (o["optionId"] for o in opts if "allow" in str(o.get("kind", ""))),
                            opts[0]["optionId"] if opts else "allow",
                        )
                        await _send(
                            {
                                "jsonrpc": "2.0",
                                "id": srv_id,
                                "result": {"outcome": {"outcome": "selected", "optionId": chosen}},
                            }
                        )
                    else:
                        await _send({"jsonrpc": "2.0", "id": srv_id, "result": {}})
                    continue
                if msg.get("id") == my_id:
                    if "error" in msg:
                        raise RuntimeError(f"ACP {method} error: {msg['error']}")
                    return msg.get("result") or {}

        try:
            await _rpc(
                "initialize",
                {
                    "protocolVersion": self.protocol_version,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "spawnflow", "version": "0.1.0"},
                },
            )
            sess = await _rpc("session/new", {"cwd": str(ctx.workdir), "mcpServers": []})
            session_id = str(sess.get("sessionId") or "")
            ctx.set_meta(acp_session_id=session_id)
            res = await _rpc(
                "session/prompt",
                {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]},
            )
            if not chunks and isinstance(res, dict) and res.get("text"):
                chunks.append(str(res["text"]))
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except TimeoutError:
                _kill_group(proc)
                await proc.communicate()
        except BaseException:
            _kill_group(proc)
            await proc.communicate()
            raise

        text = "".join(chunks).strip()
        return TurnResult(
            text=text,
            wants_idle=True,
            idle_reason="turn_done",
            event_data={"text": text[:200]},
        )
