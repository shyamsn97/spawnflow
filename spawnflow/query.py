"""Synchronous queries through a graph-scoped host or the local provider clients."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .harness.llm import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL, direct_llm_query

__all__ = ["DEFAULT_ANTHROPIC_MODEL", "DEFAULT_OPENAI_MODEL", "direct_llm_query", "llm_query"]


def llm_query(
    prompt: str,
    *,
    model: str | None = None,
    system: str = "",
    timeout: float = 120.0,
) -> str:
    """Fast one-shot sub-LLM call.

    When `SPAWNFLOW_URL` is set, routes through the host `Server` (`/tool/llm_query`) so
    credentials stay on the host and usage is recorded on the `Graph`. Otherwise calls
    OpenAI/Anthropic directly using host env vars.
    """
    server_url = os.environ.get("SPAWNFLOW_URL", "").rstrip("/")
    if server_url:
        payload: dict[str, Any] = {"prompt": prompt}
        if model:
            payload["model"] = model
        if system:
            payload["system"] = system
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        agent_id = os.environ.get("SPAWNFLOW_AGENT_ID")
        if agent_id:
            headers["X-RLM-Agent-Id"] = agent_id
        if lease := os.environ.get("SPAWNFLOW_LEASE"):
            headers["X-Spawnflow-Lease"] = lease
        elif controller := os.environ.get("SPAWNFLOW_CONTROLLER"):
            headers["X-Spawnflow-Controller"] = controller
        req = urllib.request.Request(
            f"{server_url}/tool/llm_query",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"spawnflow llm_query failed ({err.code}): {detail[:400]}") from None
        res = data.get("result")
        return res if isinstance(res, str) else json.dumps(res)

    text, _ = direct_llm_query(prompt, model=model, system=system, timeout=timeout)
    return text
