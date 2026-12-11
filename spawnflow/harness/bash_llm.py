"""Built-in Python LLM + `bash` tool harness (`BashHarness`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..graph.types import Message
from .base import TurnContext, TurnResult
from .bash import BASH_TOOL, BashRunner, LocalBashRunner
from .llm import BadRequestError, LLMClient, LLMResponse, build_client

NO_BASH_NUDGE = "[error: no bash tool call — run `bash` to keep working, or run `spawnflow idle` when finished/waiting]"
MAX_NO_BASH_STREAK = 3


@dataclass
class BashHarness:
    """Default built-in harness: one LLM completion + `bash` tool execution per turn."""

    model: str = ""
    reasoning_effort: str | None = None
    require_bash: bool = True
    client: LLMClient | None = None
    runner: BashRunner = field(default_factory=LocalBashRunner)
    _owned_client: LLMClient | None = field(default=None, init=False, repr=False, compare=False)
    _no_bash_streak: dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_client(self) -> LLMClient:
        if self.client is not None:
            return self.client
        if self._owned_client is None:
            self._owned_client = build_client(self.model, reasoning_effort=self.reasoning_effort)
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None:
            aclose = getattr(self._owned_client, "aclose", None)
            if aclose is not None:
                await aclose()
            self._owned_client = None

    async def _complete_with_recovery(self, ctx: TurnContext, msgs: list[Message]) -> LLMResponse:
        client = self._get_client()
        resp: LLMResponse | None = None
        for attempt in range(3):
            try:
                resp = await client.complete(
                    self.model,
                    ctx.system,
                    msgs,
                    [BASH_TOOL],
                    store=None,  # type: ignore[arg-type]
                )
            except BadRequestError:
                refreshed = ctx.strip_reasoning()
                msgs = refreshed if refreshed else msgs
                resp = await client.complete(
                    self.model,
                    ctx.system,
                    msgs,
                    [BASH_TOOL],
                    store=None,  # type: ignore[arg-type]
                )
            if resp.text.strip() or resp.calls or resp.incomplete or attempt == 2:
                return resp
        assert resp is not None
        return resp

    async def step(self, ctx: TurnContext) -> TurnResult:
        msgs = list(ctx.messages)
        if ctx.meter:
            msgs.append(Message(sha="", role="user", text=ctx.meter))

        resp = await self._complete_with_recovery(ctx, msgs)
        calls = resp.calls

        # Truncated response with no tool call -> inject continuation note
        if resp.incomplete and not calls:
            return TurnResult(
                text=resp.text,
                usage=resp.usage,
                messages=(
                    {
                        "role": "assistant",
                        "text": resp.text,
                        "reasoning_items": list(resp.reasoning_items),
                        "usage": resp.usage.as_dict(),
                    },
                    {
                        "role": "user",
                        "text": "[response truncated — continue with a bash tool call]",
                    },
                ),
                wants_idle=False,
                event_data={"incomplete": True, "usage": resp.usage.as_dict()},
            )

        # Plain text reply with NO bash call
        if not calls:
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "text": resp.text,
                "reasoning_items": list(resp.reasoning_items),
                "usage": resp.usage.as_dict(),
            }
            if not self.require_bash:
                return TurnResult(
                    text=resp.text,
                    usage=resp.usage,
                    messages=(asst_msg,),
                    wants_idle=True,
                    idle_reason="idle",
                    event_data={"text": resp.text[:200], "usage": resp.usage.as_dict()},
                )

            streak = self._no_bash_streak.get(ctx.agent_id, 0) + 1
            self._no_bash_streak[ctx.agent_id] = streak
            if streak >= MAX_NO_BASH_STREAK:
                self._no_bash_streak[ctx.agent_id] = 0
                return TurnResult(
                    text=resp.text,
                    usage=resp.usage,
                    messages=(asst_msg,),
                    wants_idle=True,
                    idle_reason="no_bash_limit",
                    event_data={"text": resp.text[:200], "usage": resp.usage.as_dict()},
                )

            return TurnResult(
                text=resp.text,
                usage=resp.usage,
                messages=(
                    asst_msg,
                    {"role": "user", "text": NO_BASH_NUDGE},
                ),
                wants_idle=False,
                event_data={"no_bash": True, "usage": resp.usage.as_dict()},
            )

        # Normal bash tool call(s)
        self._no_bash_streak[ctx.agent_id] = 0
        tool_msgs: list[dict[str, Any]] = []
        for tc in calls:
            tc_id = str(tc.get("id", "call_0"))
            if tc.get("invalid"):
                tool_msgs.append(
                    {
                        "role": "tool",
                        "text": f"[invalid bash tool call: {tc['invalid']}]",
                        "call_id": tc_id,
                    }
                )
                continue
            cmd = str(tc.get("command", ""))
            timeout = float(tc["timeout"]) if tc.get("timeout") is not None else 120.0
            ctx.emit_tool_start(cmd)
            res = await self.runner.run(
                ctx.workdir,
                cmd,
                timeout=timeout,
                env=ctx.env,
                bin_dir=ctx.bin_dir,
            )
            out_text = res.output
            if res.exit_code != 0:
                out_text = f"{out_text}\n[exit code: {res.exit_code}]".lstrip()
            tool_msgs.append({"role": "tool", "text": out_text, "call_id": tc_id})

        return TurnResult(
            text=resp.text,
            usage=resp.usage,
            messages=(
                {
                    "role": "assistant",
                    "text": resp.text,
                    "tool_calls": list(calls),
                    "reasoning_items": list(resp.reasoning_items),
                    "usage": resp.usage.as_dict(),
                },
                *tool_msgs,
            ),
            wants_idle=False,
            idle_reason="idle",
            event_data={
                "tool_calls": [str(tc.get("command", ""))[:120] for tc in calls],
                "usage": resp.usage.as_dict(),
            },
        )
