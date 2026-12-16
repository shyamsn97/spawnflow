"""Generic CLI harness with presets for Claude Code, Codex and Pi."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..cli import CLAUDE_DELEGATION_TOOLS
from ..graph.types import Usage
from ..guidance import render_prompt
from .base import TurnContext, TurnResult, _build_env, _pending_task, _stream_cli
from .claude import _parse_claude_line
from .codex import _parse_codex_line
from .native import NativeStream
from .pi import _parse_pi_line


def _render_argv(template: list[str], values: dict[str, str]) -> list[str]:
    return [part.format_map(values) for part in template]


@dataclass
class ShellHarness:
    """Generic CLI harness driven by `start` / same-agent `resume` argv templates.

    Supports any external coding CLI (Claude Code, Codex, Cursor CLI, Pi, custom scripts)
    through one lightweight subprocess runner with automatic `SPAWNFLOW_URL`,
    `SPAWNFLOW_AGENT_ID`, and `PATH` injection.
    """

    start: list[str]
    resume: list[str] | None = None
    fork: list[str] | None = None  # Accepted for legacy serialized harness specs only.
    parse_line: Callable[[str, TurnContext, dict[str, Any]], None] | None = None
    session_meta_key: str = "session_id"
    timeout: float = 600.0
    env: dict[str, str] = field(default_factory=dict)
    model: str | None = None
    _label: str = "shell"

    @classmethod
    def claude(
        cls,
        *,
        model: str | None = None,
        permission_mode: str = "bypassPermissions",
        max_budget_usd: float | None = None,
        extra_args: tuple[str, ...] = (),
        timeout: float = 600.0,
        executable: str = "claude",
    ) -> ShellHarness:
        base = [executable, "-p", "{prompt}", "--output-format", "stream-json", "--verbose"]
        if model:
            base.extend(["--model", model])
        if permission_mode == "bypassPermissions":
            base.append("--dangerously-skip-permissions")
        elif permission_mode:
            base.extend(["--permission-mode", permission_mode])
        if max_budget_usd is not None:
            base.extend(["--max-budget-usd", f"{max_budget_usd:.4f}"])
        base.extend(["--disallowedTools", ",".join(CLAUDE_DELEGATION_TOOLS)])
        return cls(
            start=[*base, *extra_args],
            resume=[*base, "--resume", "{session_id}", *extra_args],
            parse_line=_parse_claude_line,
            session_meta_key="claude_session_id",
            timeout=timeout,
            model=model,
            _label="claude",
        )

    @classmethod
    def codex(
        cls,
        *,
        model: str | None = None,
        bypass_sandbox: bool = True,
        extra_args: tuple[str, ...] = (),
        timeout: float = 600.0,
        executable: str = "codex",
    ) -> ShellHarness:
        tail = ["--json", "--skip-git-repo-check"]
        if bypass_sandbox:
            tail.append("--dangerously-bypass-approvals-and-sandbox")
        if model:
            tail.extend(["-m", model])
        tail.extend(extra_args)
        tail.extend(["--disable", "multi_agent", "--disable", "multi_agent_v2"])
        tail.append("{prompt}")
        return cls(
            start=[executable, "exec", *tail],
            resume=[executable, "exec", "resume", "{session_id}", *tail],
            parse_line=_parse_codex_line,
            session_meta_key="codex_thread_id",
            timeout=timeout,
            model=model,
            _label="codex",
        )

    @classmethod
    def pi(
        cls,
        *,
        model: str | None = None,
        extra_args: tuple[str, ...] = (),
        timeout: float = 600.0,
        executable: str = "pi",
    ) -> ShellHarness:
        base = [executable, "--mode", "json", "--no-extensions", "-p"]
        if model:
            base.extend(["--model", model])
        return cls(
            start=[*base, *extra_args, "{prompt}"],
            resume=[*base, "--session", "{session_id}", *extra_args, "{prompt}"],
            parse_line=_parse_pi_line,
            session_meta_key="pi_session_id",
            timeout=timeout,
            model=model,
            _label="pi",
        )

    @classmethod
    def from_spec(cls, spec: str, *, timeout: float = 600.0) -> ShellHarness:
        """Parse `claude[:model]`, `codex[:model]`, `pi[:model]`, or `cmd:<template>`."""
        s = spec.strip()
        if not s:
            raise ValueError("harness spec cannot be empty")
        name, _, model = s.partition(":")
        presets = {"claude": cls.claude, "codex": cls.codex, "pi": cls.pi}
        if name in presets:
            return presets[name](model=model.strip() or None, timeout=timeout)
        argv = shlex.split(s.removeprefix("cmd:"))
        if not argv:
            raise ValueError("cmd: harness spec requires a command")
        if not any("{prompt}" in tok for tok in argv):
            argv.append("{prompt}")
        return cls(start=argv, timeout=timeout)

    async def step(self, ctx: TurnContext) -> TurnResult:
        prev_sid = ctx.meta.get(self.session_meta_key)
        restored = ctx.meta.get("_spawnflow_restored")
        if restored and ctx.meta.get("_session_meta_key") != self.session_meta_key:
            prev_sid = None
        prompt = _pending_task(ctx, fresh=not (prev_sid and self.resume is not None))
        append_system = ""
        if prev_sid and self.resume is not None:
            template = self.resume
        else:
            template = self.start
            fresh = render_prompt(
                prompt,
                ctx.system,
                ctx.guidance,
                ctx.skills,
                kind=self._label,
                workdir=ctx.workdir,
            )
            prompt = fresh.prompt
            if fresh.channel == "append-system":
                append_system = fresh.instructions

        values = {
            "prompt": prompt,
            "session_id": str(prev_sid or ""),
            "parent_session_id": "",
            "workdir": str(ctx.workdir),
            "agent_id": ctx.agent_id,
            "agent_name": ctx.name,
        }
        argv = _render_argv(template, values)
        if append_system:
            flag = "--append-system-prompt"
            if flag in template:
                index = template.index(flag) + 1
                argv[index] = f"{append_system}\n\n{argv[index]}"
            else:
                argv.extend([flag, append_system])

        state: dict[str, Any] = {}
        native = None
        if self.parse_line in (_parse_claude_line, _parse_codex_line, _parse_pi_line):
            native = state["native"] = NativeStream(ctx)

        def _on_line(line: str) -> None:
            if self.parse_line is not None:
                self.parse_line(line, ctx, state)

        merged_env = _build_env(ctx.env, ctx.bin_dir, self.env)
        stdout, stderr, code = await _stream_cli(
            argv,
            cwd=ctx.workdir,
            env=merged_env,
            timeout=self.timeout,
            on_line=_on_line,
        )

        if state.get("session_id"):
            ctx.set_meta(
                _session_meta_key=self.session_meta_key,
                **{self.session_meta_key: state["session_id"]},
                **state.get("session_meta", {}),
            )

        gaps = native.finish(code) if native else ()
        replies = native.replies if native else state.get("replies")
        if state.get("text"):
            text = str(state["text"])
        elif replies:
            text = "\n".join(replies).strip()
        elif code != 0:
            detail = stderr if native else stderr or stdout
            text = f"[{self._label} exit {code}]: {detail.strip()}"
        elif native:
            # Never fall back to raw vendor JSON (reasoning, session IDs, etc.).
            text = ""
        else:
            text = stdout.strip() or stderr.strip()

        usage = state.get("usage")
        if not isinstance(usage, Usage):
            usage = Usage()

        return TurnResult(
            text=text,
            usage=usage,
            wants_idle=True,
            idle_reason="turn_done",
            event_data={"text": text[:200], "usage": usage.as_dict()},
            gaps=gaps,
        )
