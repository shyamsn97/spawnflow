"""Offline checks for the direct provider, graph proxy and harness lifecycles."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from spawnflow import query
from spawnflow.graph.types import Message, Usage
from spawnflow.harness import llm
from spawnflow.harness.base import _stream_cli
from spawnflow.harness.bash import LocalBashRunner


def test_direct_query_uses_provider_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPAWNFLOW_LLM_MODEL", "configured-model")
    monkeypatch.delenv("SPAWNFLOW_URL", raising=False)
    usage = Usage(input_tokens=7, output_tokens=3, cached_tokens=2, cost_usd=0.01)
    closed = []

    class Client:
        async def complete(self, model, system, messages, tools, *, store):
            assert system == "brief"
            assert messages == [Message(sha="", role="user", text="ping")]
            assert tools == [] and store is None
            if model == "slow":
                await asyncio.Event().wait()
            return llm.LLMResponse(text=model, usage=usage)

        async def aclose(self):
            closed.append(self)

    def build(model, *, timeout):
        assert timeout == (0.01 if model == "slow" else 2.0)
        return Client()

    monkeypatch.setattr(llm, "build_client", build)
    assert query.llm_query("ping", system="brief", timeout=2.0) == "configured-model"

    async def from_running_loop():
        return query.direct_llm_query("ping", model="override", system="brief", timeout=2.0)

    assert asyncio.run(from_running_loop()) == ("override", usage)
    with pytest.raises(TimeoutError):
        query.direct_llm_query("ping", model="slow", system="brief", timeout=0.01)
    assert len(closed) == 3


def test_graph_query_keeps_scope_and_credentials_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPAWNFLOW_URL", "http://localhost/graphs/g1/")
    monkeypatch.setenv("SPAWNFLOW_AGENT_ID", "a1")
    monkeypatch.setenv("SPAWNFLOW_LEASE", "turn1")
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    monkeypatch.setenv("SPAWNFLOW_ENGINE_TOKEN", "private")

    def post(req, timeout):
        assert req.full_url == "http://localhost/graphs/g1/tool/llm_query"
        assert req.get_header("X-rlm-agent-id") == "a1"
        assert req.get_header("X-spawnflow-lease") == "turn1"
        assert "private" not in str(req.headers)
        assert json.loads(req.data) == {"prompt": "p", "system": "s", "model": "m"}
        assert timeout == 8.0
        return BytesIO(b'{"result":"ok"}')

    monkeypatch.setattr(query.urllib.request, "urlopen", post)
    assert query.llm_query("p", system="s", model="m", timeout=8.0) == "ok"


def test_byom_credentials_and_versioned_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-forwarded")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example.test/v1/")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")
    client = llm.build_client("qwen", timeout=7.0)
    assert isinstance(client, llm.OpenAIClient)
    try:
        assert client.api == "chat"
        assert str(client._client.base_url).rstrip("/") == "https://gateway.example.test/v1"
        assert client._client.api_key == "gateway-token"
        assert client._client.timeout == 7.0
    finally:
        asyncio.run(client.aclose())


def test_provider_errors_do_not_echo_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    import openai

    monkeypatch.setenv("OPENAI_API_KEY", "private")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    async def reject(**kwargs):
        response = httpx.Response(401, request=httpx.Request("POST", "https://provider.test"))
        raise openai.AuthenticationError("Incorrect API key: private", response=response, body={})

    fake = SimpleNamespace(responses=SimpleNamespace(create=reject))
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: fake)
    with pytest.raises(RuntimeError, match="401") as exc:
        query.direct_llm_query("ping", model="gpt")
    assert "private" not in str(exc.value)


@pytest.mark.parametrize("shell", [True, False])
def test_cancel_reaps_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: bool
) -> None:
    async def run():
        started = asyncio.get_running_loop().create_future()
        create = asyncio.create_subprocess_exec

        async def capture(*args, **kwargs):
            proc = await create(*args, **kwargs)
            started.set_result(proc)
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
        command = (
            _stream_cli(
                [sys.executable, "-c", "import time; time.sleep(15)"],
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=30.0,
                on_line=lambda _: None,
            )
            if shell
            else LocalBashRunner().run(tmp_path, "sleep 15")
        )
        task = asyncio.create_task(command)
        proc = await asyncio.wait_for(started, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert proc.returncode is not None

    asyncio.run(run())
