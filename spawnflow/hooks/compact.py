"""Lossless context compaction hook (`Compact`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..graph import Agent, Message

if TYPE_CHECKING:
    from ..flow import Flow


@dataclass
class Compact:
    """Lossless context compaction hook: summarizes older turns via `flow.llm_query` in `before_step`."""

    max_tokens: int | None = 80_000
    max_chars: int | None = None
    max_messages: int | None = None
    keep_head: int = 1
    keep_recent: int = 6
    model: str | None = None
    profiles: set[str] | None = None
    compact_external: bool = False
    prompt: str = (
        "Summarize the agent's progress, key findings, files created/edited, and remaining work "
        "from these earlier turns concisely and accurately so the agent can continue seamlessly."
    )

    def _should_compact(self, agent: Agent, msgs: list[Message]) -> bool:
        if len(msgs) <= self.keep_head + self.keep_recent + 1:
            return False
        if self.max_messages is not None and len(msgs) > self.max_messages:
            return True
        total_chars = sum(len(m.text) + sum(len(str(tc)) for tc in m.all_tool_calls) for m in msgs)
        if self.max_chars is not None and total_chars > self.max_chars:
            return True
        if self.max_tokens is not None:
            last_in = 0
            for snap in reversed(agent.history):
                if snap.op == "step" and snap.usage.input_tokens:
                    last_in = snap.usage.input_tokens
                    break
            est_tokens = last_in if last_in else total_chars // 4
            if est_tokens > self.max_tokens:
                return True
        return False

    async def before_step(self, flow: Flow, agent: Agent) -> None:
        if self.profiles is not None and agent.profile not in self.profiles:
            return
        prof = flow.profiles.get(agent.profile)
        if not self.compact_external and prof is not None and prof.harness is not None:
            # External CLI harnesses (Claude Code, Codex, ACP) manage their own persistent
            # session compaction via --resume and do not re-read graph messages after turn 1.
            from ..harness.bash_llm import BashHarness

            if not isinstance(prof.harness, BashHarness):
                return
        msgs = agent.messages()
        if not self._should_compact(agent, msgs):
            return
        tail_start = max(self.keep_head, len(msgs) - self.keep_recent)
        while tail_start > self.keep_head and msgs[tail_start].role == "tool":
            tail_start -= 1
        if tail_start <= self.keep_head:
            return
        middle = msgs[self.keep_head : tail_start]
        lines: list[str] = []
        for idx, m in enumerate(middle, start=self.keep_head):
            cmd_hint = ""
            if m.all_tool_calls:
                cmds = [str(tc.get("command", ""))[:200] for tc in m.all_tool_calls]
                cmd_hint = f" [bash: {'; '.join(cmds)}]"
            body = m.text[:2000]
            lines.append(f"[{idx}] {m.role}{cmd_hint}: {body}")
        transcript = "\n".join(lines)
        target_model = (
            self.model
            or (prof.model if prof is not None else None)
            or (str(getattr(prof.harness, "model", "") or "") if prof is not None else None)
            or None
        )
        summary = await flow.llm_query(
            transcript, model=target_model, system=self.prompt, agent=agent
        )
        agent.compact(
            summary.strip() or "(empty summary)",
            keep_head=self.keep_head,
            keep_tail=self.keep_recent,
        )
