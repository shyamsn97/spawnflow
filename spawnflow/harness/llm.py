"""Minimal async LLM clients (OpenAI Responses API + Chat Completions fallback, Anthropic)."""

from __future__ import annotations

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from ..graph import Message, ObjectStore, Usage
from .history import project_history

DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"


class BadRequestError(Exception):
    """Raised when the provider rejects the request payload (HTTP 400)."""


async def _create(sdk: Any, create: Any, **kwargs: Any) -> Any:
    """Provider error bodies can echo API keys. Only report the failure type and status."""
    try:
        return await create(**kwargs)
    except sdk.BadRequestError as exc:
        if (
            getattr(exc, "code", "") == "context_length_exceeded"
            or "prompt is too long" in str(exc).lower()
        ):
            raise ValueError(
                "History exceeds the model's context limit; edit the context before retrying"
            ) from None
        raise BadRequestError(f"{sdk.__name__} rejected the request (HTTP 400)") from None
    except sdk.APIStatusError as exc:
        raise RuntimeError(
            f"{sdk.__name__} {type(exc).__name__} (HTTP {exc.status_code})"
        ) from None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_call: dict[str, Any] | None = None  # backwards-compat single call
    tool_calls: tuple[dict[str, Any], ...] = ()
    reasoning_items: tuple[dict[str, Any], ...] = ()
    incomplete: bool = False
    usage: Usage = Usage()

    @property
    def calls(self) -> tuple[dict[str, Any], ...]:
        if self.tool_calls:
            return self.tool_calls
        return (self.tool_call,) if self.tool_call else ()


class LLMClient(Protocol):
    async def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore | None,
    ) -> LLMResponse: ...


async def one_shot(
    client: LLMClient,
    prompt: str,
    *,
    model: str,
    system: str = "",
    store: ObjectStore | None = None,
) -> LLMResponse:
    """Complete a single user message without tools. The caller owns the client and usage."""
    return await client.complete(
        model, system, [Message(sha="", role="user", text=prompt)], [], store=store
    )


def _parse_bash_args(raw_args: str | None, tc_id: str) -> dict[str, Any]:
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            return {"id": tc_id, "command": "", "invalid": "arguments must be a JSON object"}
    except json.JSONDecodeError as exc:
        return {"id": tc_id, "command": "", "invalid": f"arguments are not valid JSON ({exc})"}
    return {
        "id": tc_id,
        "command": str(args.get("command", "")),
        "timeout": args.get("timeout"),
    }


def _to_responses_input(messages: list[Message], store: ObjectStore | None) -> list[dict[str, Any]]:
    """Serialize frozen `Message`s to OpenAI Responses API input items (preserving reasoning)."""
    items: list[dict[str, Any]] = []
    for m in project_history(messages):
        if m.role == "assistant":
            for r_item in m.reasoning_items:
                items.append(dict(r_item))
            if m.text:
                items.append({"role": "assistant", "content": m.text})
            for tc in m.all_tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": "bash",
                        "arguments": json.dumps(tc["input"]),
                    }
                )
        elif m.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": m.call_id or "call_0",
                    "output": m.text,
                }
            )
        else:
            items.append({"role": "user", "content": m.text})
    return items


def _to_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", **t["function"]} for t in tools]


def _to_openai_messages(
    system: str, messages: list[Message], store: ObjectStore | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for m in project_history(messages):
        if m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.text or ""}
            if m.all_tool_calls:
                msg["tool_calls"] = []
                for tc in m.all_tool_calls:
                    msg["tool_calls"].append(
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps(tc["input"])},
                        }
                    )
            out.append(msg)
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.call_id or "call_0", "content": m.text})
        else:
            out.append({"role": "user", "content": m.text})
    return out


class OpenAIClient:
    """Async OpenAI client: Responses API by default, Chat Completions for custom `base_url`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        api: str | None = None,
        timeout: float | None = None,
        client: Any = None,
    ) -> None:
        import openai

        effective_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        effective_timeout = (
            timeout if timeout is not None else (600.0 if effective_base_url else 120.0)
        )
        self._openai = openai
        self._client = (
            client
            if client is not None
            else openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=effective_timeout)
        )
        self.reasoning_effort = reasoning_effort
        self.api = api or ("chat" if effective_base_url else "responses")

    async def aclose(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if close_fn is not None:
            await close_fn()

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore | None,
    ) -> LLMResponse:
        if self.api == "responses":
            return await self._complete_responses(model, system, messages, tools, store=store)
        return await self._complete_chat(model, system, messages, tools, store=store)

    async def _complete_responses(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore | None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "instructions": system,
            "input": _to_responses_input(messages, store),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if tools:
            kwargs["tools"] = _to_responses_tools(tools)
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        resp = await _create(self._openai, self._client.responses.create, **kwargs)

        texts: list[str] = []
        tcs: list[dict[str, Any]] = []
        reasoning_items: list[dict[str, Any]] = []

        for item in getattr(resp, "output", None) or ():
            itype = getattr(item, "type", None) or (
                item.get("type") if isinstance(item, dict) else None
            )
            if itype == "reasoning":
                raw = (
                    item.model_dump(exclude_none=True)
                    if hasattr(item, "model_dump")
                    else dict(item)
                )
                raw.pop("status", None)
                reasoning_items.append(raw)
            elif itype == "message":
                content = (
                    getattr(item, "content", None)
                    if not isinstance(item, dict)
                    else item.get("content")
                ) or ()
                for part in content:
                    ptype = getattr(part, "type", None) or (
                        part.get("type") if isinstance(part, dict) else None
                    )
                    if ptype in ("output_text", "text"):
                        t = (
                            getattr(part, "text", "")
                            if not isinstance(part, dict)
                            else part.get("text", "")
                        )
                        if t:
                            texts.append(str(t))
            elif itype == "function_call":
                cid = (
                    getattr(item, "call_id", None)
                    if not isinstance(item, dict)
                    else item.get("call_id")
                )
                raw_args = (
                    getattr(item, "arguments", None)
                    if not isinstance(item, dict)
                    else item.get("arguments")
                )
                tcs.append(_parse_bash_args(raw_args, str(cid or f"call_{len(tcs)}")))

        u = getattr(resp, "usage", None)
        cached = 0
        if u and getattr(u, "input_tokens_details", None):
            cached = int(getattr(u.input_tokens_details, "cached_tokens", 0) or 0)
        usage = Usage(
            input_tokens=int(getattr(u, "input_tokens", 0) or 0),
            output_tokens=int(getattr(u, "output_tokens", 0) or 0),
            cached_tokens=cached,
        )
        incomplete = getattr(resp, "status", None) == "incomplete"
        return LLMResponse(
            text="\n".join(texts),
            tool_call=tcs[0] if tcs else None,
            tool_calls=tuple(tcs),
            reasoning_items=tuple(reasoning_items),
            incomplete=incomplete,
            usage=usage,
        )

    async def _complete_chat(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore | None,
    ) -> LLMResponse:
        payload = _to_openai_messages(system, messages, store)
        kwargs: dict[str, Any] = {"model": model, "messages": payload}
        if tools:
            kwargs["tools"] = tools
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        resp = await _create(self._openai, self._client.chat.completions.create, **kwargs)

        choice_obj = resp.choices[0]
        choice = choice_obj.message
        text = choice.content or ""
        tcs: list[dict[str, Any]] = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                tcs.append(_parse_bash_args(tc.function.arguments, str(tc.id)))
        u = resp.usage
        cached = 0
        if u and getattr(u, "prompt_tokens_details", None):
            cached = int(getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0)
        usage = Usage(
            input_tokens=int(getattr(u, "prompt_tokens", 0) or getattr(u, "input_tokens", 0) or 0),
            output_tokens=int(
                getattr(u, "completion_tokens", 0) or getattr(u, "output_tokens", 0) or 0
            ),
            cached_tokens=cached,
        )
        incomplete = getattr(choice_obj, "finish_reason", None) == "length"
        return LLMResponse(
            text=text,
            tool_call=tcs[0] if tcs else None,
            tool_calls=tuple(tcs),
            incomplete=incomplete,
            usage=usage,
        )


def _to_anthropic_messages(
    messages: list[Message], store: ObjectStore | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in project_history(messages):
        if m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            for tc in m.all_tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": "bash",
                        "input": tc["input"],
                    }
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        elif m.role == "tool":
            if out[-1]["role"] != "user":
                out.append({"role": "user", "content": []})
            result = {"type": "tool_result", "tool_use_id": m.call_id, "content": m.text}
            if (getattr(m, "outcome", None) or {}).get("status") == "error":
                result["is_error"] = True
            out[-1]["content"].append(result)
        else:
            out.append({"role": "user", "content": m.text})
    return out


class AnthropicClient:
    """Thin wrapper over `anthropic.AsyncAnthropic`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        max_tokens: int = 8192,
        timeout: float = 120.0,
        client: Any = None,
    ) -> None:
        import anthropic

        self._anthropic = anthropic
        if client is not None:
            self._client = client
        else:
            kwargs: dict[str, Any] = {"timeout": timeout}
            if api_key is not None:
                kwargs["api_key"] = api_key
            elif not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_AUTH_TOKEN"):
                kwargs["auth_token"] = os.environ["ANTHROPIC_AUTH_TOKEN"]
            self._client = anthropic.AsyncAnthropic(**kwargs)
        self._max_tokens = max_tokens

    async def aclose(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if close_fn is not None:
            await close_fn()

    async def complete(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        store: ObjectStore | None,
    ) -> LLMResponse:
        anth_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {}),
            }
            for t in tools
        ]
        kwargs: dict[str, Any] = {
            "model": model,
            "system": system,
            "messages": _to_anthropic_messages(messages, store),
            "max_tokens": self._max_tokens,
        }
        if anth_tools:
            kwargs["tools"] = anth_tools
        resp = await _create(self._anthropic, self._client.messages.create, **kwargs)

        texts: list[str] = []
        tcs: list[dict[str, Any]] = []
        for blk in resp.content:
            if blk.type == "text":
                texts.append(blk.text)
            elif blk.type == "tool_use":
                inp = dict(blk.input or {})
                tcs.append(
                    {
                        "id": blk.id,
                        "command": str(inp.get("command", "")),
                        "timeout": inp.get("timeout"),
                    }
                )
        u = resp.usage
        usage = Usage(
            input_tokens=int(getattr(u, "input_tokens", 0) or 0),
            output_tokens=int(getattr(u, "output_tokens", 0) or 0),
            cached_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        )
        incomplete = getattr(resp, "stop_reason", None) == "max_tokens"
        return LLMResponse(
            text="\n".join(texts),
            tool_call=tcs[0] if tcs else None,
            tool_calls=tuple(tcs),
            incomplete=incomplete,
            usage=usage,
        )


def build_client(
    model: str, *, reasoning_effort: str | None = None, timeout: float | None = None
) -> LLMClient:
    """Select the wire protocol by endpoint and model, independent of installed SDKs."""
    openai_base = os.environ.get("OPENAI_BASE_URL")
    anth_base = os.environ.get("ANTHROPIC_BASE_URL")
    anth_key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    if not openai_base and model.lower().startswith("claude"):
        if not anth_key:
            raise RuntimeError("ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN is required")
        return AnthropicClient(timeout=120.0 if timeout is None else timeout)
    if not openai_base and anth_base:
        # Non-Claude BYOM models use the gateway's Chat Completions endpoint.
        # Never let the SDK pick up OPENAI_API_KEY for this unrelated host.
        base = anth_base.rstrip("/")
        return OpenAIClient(
            api_key=anth_key or "unused",
            base_url=base if base.endswith("/v1") else f"{base}/v1",
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")
    return OpenAIClient(reasoning_effort=reasoning_effort, timeout=timeout)


def _default_model() -> str:
    if model := os.environ.get("SPAWNFLOW_LLM_MODEL"):
        return model
    if not os.environ.get("OPENAI_API_KEY") and (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        return DEFAULT_ANTHROPIC_MODEL
    return DEFAULT_OPENAI_MODEL


def direct_llm_query(
    prompt: str,
    *,
    model: str | None = None,
    system: str = "",
    timeout: float = 120.0,
) -> tuple[str, Usage]:
    """Synchronous host query. Never route back through SPAWNFLOW_URL."""
    target = model or _default_model()

    async def run() -> tuple[str, Usage]:
        client = build_client(target, timeout=timeout)
        try:
            # Bound the whole request, including any SDK retries.
            async with asyncio.timeout(timeout):
                response = await one_shot(client, prompt, model=target, system=system)
            return response.text, response.usage
        finally:
            if close := getattr(client, "aclose", None):
                await close()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(run())
    # Synchronous callers in a notebook or event loop cannot nest asyncio.run().
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, run()).result()
