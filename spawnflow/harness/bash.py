"""Built-in BashHarness, its single bash tool, and local/container runners."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from ..graph.types import Message
from ..guidance import render_prompt
from .base import TurnContext, TurnResult, _build_env, _kill_group
from .history import bash_call, project_history
from .llm import BadRequestError, LLMClient, LLMResponse, build_client

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in your workspace. You choose the timeout.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds (default 120).",
                },
            },
            "required": ["command"],
        },
    },
}


@dataclass(frozen=True)
class BashResult:
    output: str
    exit_code: int
    timed_out: bool = False
    truncated_path: str | None = None


class BashRunner(Protocol):
    async def run(
        self,
        workdir: Path,
        command: str,
        *,
        timeout: float = 120.0,
        env: dict[str, str] | None = None,
        bin_dir: Path | None = None,
    ) -> BashResult: ...


def _sync_text_file(dst: Path, text: str, *, mode: int | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.read_text(encoding="utf-8") != text:
        dst.write_text(text, encoding="utf-8")
        if mode is not None:
            dst.chmod(mode)


def ensure_cli_shim(bin_dir: Path) -> Path:
    """Create a portable, stdlib-only `spawnflow` executable (works locally, in Docker, and on Modal)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    pkg_root = Path(__file__).resolve().parent.parent

    shim = bin_dir / "spawnflow"
    client_src = (pkg_root / "cli" / "main.py").read_text(encoding="utf-8")
    _sync_text_file(shim, "#!/usr/bin/env python3\n" + client_src, mode=0o755)

    # Keep graph inspection and skill references available in containers
    # without a separate Python installation of spawnflow.
    bundle_pkg = bin_dir / "_spawnflow" / "spawnflow"
    _sync_text_file(bundle_pkg / "__init__.py", '"""Bundled stdlib-only spawnflow shim."""\n')
    for mod in ("__init__.py", "graph.py", "main.py", "mcp.py"):
        _sync_text_file(
            bundle_pkg / "cli" / mod,
            (pkg_root / "cli" / mod).read_text(encoding="utf-8"),
        )
    for mod in ("__init__.py", "store.py", "types.py", "graph.py", "agent.py", "git.py"):
        _sync_text_file(
            bundle_pkg / "graph" / mod,
            (pkg_root / "graph" / mod).read_text(encoding="utf-8"),
        )
    skills = pkg_root / "skills"
    for src in (skills / "__init__.py", *(skills / "spawnflow").rglob("*.md")):
        _sync_text_file(bundle_pkg / src.relative_to(pkg_root), src.read_text(encoding="utf-8"))
    return bin_dir


def _finalize_output(
    raw_out: bytes,
    exit_code: int,
    timed_out: bool,
    timeout: float,
    workdir: Path,
    max_output_chars: int,
) -> BashResult:
    text = raw_out.decode("utf-8", errors="replace")
    truncated_path: str | None = None
    if len(text) > max_output_chars:
        full_path = workdir / ".spawnflow" / "last_output.txt"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(text, encoding="utf-8")
        truncated_path = ".spawnflow/last_output.txt"
        half = max_output_chars // 2
        omitted = len(text) - max_output_chars
        text = (
            f"{text[:half]}\n\n[... {omitted:,} chars omitted; full output in {truncated_path} ...]\n\n"
            f"{text[-half:]}"
        )
    if timed_out:
        text = f"{text}\n[command timed out after {timeout:.0f}s]".lstrip()
    return BashResult(
        output=text,
        exit_code=exit_code,
        timed_out=timed_out,
        truncated_path=truncated_path,
    )


async def _run_command(
    argv: list[str],
    timeout: float,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[bytes, int, bool]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    # Keep the reader alive to drain pipes and retain partial output on timeout.
    reader = asyncio.create_task(proc.communicate())
    try:
        raw, _ = await asyncio.wait_for(asyncio.shield(reader), timeout=max(1.0, timeout))
    except (TimeoutError, asyncio.CancelledError) as exc:
        _kill_group(proc)
        raw, _ = await reader
        if isinstance(exc, asyncio.CancelledError):
            raise
        return raw, 124, True
    return raw, proc.returncode or 0, False


class LocalBashRunner:
    """Runs `bash -c <command>` locally with process-group timeout and output truncation."""

    bridge_host: str = "127.0.0.1"

    def __init__(self, *, max_output_chars: int = 32_000) -> None:
        self.max_output_chars = max_output_chars

    async def run(
        self,
        workdir: Path,
        command: str,
        *,
        timeout: float = 120.0,
        env: dict[str, str] | None = None,
        bin_dir: Path | None = None,
    ) -> BashResult:
        workdir.mkdir(parents=True, exist_ok=True)
        run_env = _build_env(env, bin_dir)
        if run_env.get("SPAWNFLOW_URL"):
            for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
                run_env.pop(key, None)
        result = await _run_command(["bash", "-c", command], timeout, cwd=workdir, env=run_env)
        return _finalize_output(*result, timeout, workdir, self.max_output_chars)


class DockerBashRunner:
    """Runs bash inside a Docker container with a bind-mounted workspace and CLI shim."""

    bridge_host: str = "0.0.0.0"

    def __init__(
        self,
        image: str,
        *,
        host_gateway: str = "host.docker.internal",
        extra_args: tuple[str, ...] = (),
        max_output_chars: int = 32_000,
    ) -> None:
        self.image = image
        self.host_gateway = host_gateway
        self.extra_args = tuple(extra_args)
        self.max_output_chars = max_output_chars

    def build_cmd(
        self,
        workdir: Path,
        command: str,
        *,
        env: dict[str, str] | None = None,
        bin_dir: Path | None = None,
    ) -> list[str]:
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{workdir.resolve()}:/workspace",
            "-w",
            "/workspace",
            "--add-host",
            f"{self.host_gateway}:host-gateway",
        ]
        if bin_dir is not None:
            cmd.extend(["-v", f"{bin_dir.resolve()}:/spawnflow/bin:ro"])
        for k, v in (env or {}).items():
            if k in ("SPAWNFLOW_ENGINE_TOKEN", "SPAWNFLOW_WORKER_TOKEN"):
                continue
            if k == "SPAWNFLOW_URL":
                v = v.replace("127.0.0.1", self.host_gateway).replace("0.0.0.0", self.host_gateway)
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend(self.extra_args)
        shell_cmd = (
            f'export PATH="/spawnflow/bin:$PATH"; {command}' if bin_dir is not None else command
        )
        cmd.extend([self.image, "bash", "-c", shell_cmd])
        return cmd

    async def run(
        self,
        workdir: Path,
        command: str,
        *,
        timeout: float = 120.0,
        env: dict[str, str] | None = None,
        bin_dir: Path | None = None,
    ) -> BashResult:
        workdir.mkdir(parents=True, exist_ok=True)
        argv = self.build_cmd(workdir, command, env=env, bin_dir=bin_dir)
        # Killing the docker CLI does not stop the container owned by the daemon.
        with TemporaryDirectory() as tmp:
            cidfile = Path(tmp) / "cid"
            argv[2:2] = ["--cidfile", str(cidfile)]
            timed_out = True
            try:
                raw, code, timed_out = await _run_command(argv, timeout)
            finally:
                if timed_out and cidfile.exists() and (cid := cidfile.read_text().strip()):
                    await _run_command(["docker", "rm", "-f", cid], 5.0)
        return _finalize_output(raw, code, timed_out, timeout, workdir, self.max_output_chars)


def bash_contract(require_bash: bool) -> str:
    if not require_bash:
        return ""
    return "Use the `bash` tool every turn. Check the results before finishing your task."


NO_BASH_NUDGE = "[error: no bash tool call — use the `bash` tool this turn]"
MAX_NO_BASH_STREAK = 3


@dataclass
class BashHarness:
    """One LLM completion and its bash tool calls per turn."""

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
        if close := getattr(self._owned_client, "aclose", None):
            await close()
        self._owned_client = None

    async def _complete_with_recovery(self, ctx: TurnContext, msgs: list[Message]) -> LLMResponse:
        client = self._get_client()
        system = render_prompt(
            "",
            ctx.system,
            ctx.guidance,
            ctx.skills,
            kind="bash",
            workdir=ctx.workdir,
            contract=bash_contract(self.require_bash),
        ).instructions

        async def complete() -> LLMResponse:
            view = project_history(msgs, strip_reasoning=bool(ctx.meta.get("_spawnflow_restored")))
            return await client.complete(self.model, system, view, [BASH_TOOL], store=None)

        for _ in range(3):
            try:
                resp = await complete()
            except BadRequestError:
                if ctx.meta.get("_spawnflow_restored"):
                    # The projected copy already omits all reasoning items.
                    raise
                msgs = ctx.strip_reasoning() or msgs
                resp = await complete()
            if resp.text.strip() or resp.calls or resp.incomplete:
                break
        return resp

    async def _run_tool(self, ctx: TurnContext, tc: dict[str, Any]) -> dict[str, Any]:
        if tc.get("invalid"):
            text = f"[invalid bash tool call: {tc['invalid']}]"
            outcome = {"status": "error", "error": tc["invalid"], "truncated": False}
        else:
            cmd = str(tc.get("command", ""))
            timeout = float(tc["timeout"]) if tc.get("timeout") is not None else 120.0
            ctx.emit_tool_start(cmd)
            res = await self.runner.run(
                ctx.workdir, cmd, timeout=timeout, env=ctx.env, bin_dir=ctx.bin_dir
            )
            text = res.output
            outcome = {
                "status": "error" if res.exit_code or res.timed_out else "ok",
                "exit_code": res.exit_code,
                "truncated": res.truncated_path is not None,
                "timed_out": res.timed_out,
            }
            if res.exit_code != 0:
                text = f"{text}\n[exit code: {res.exit_code}]".lstrip()
        return {"role": "tool", "text": text, "call_id": str(tc["id"]), "outcome": outcome}

    async def step(self, ctx: TurnContext) -> TurnResult:
        msgs = list(ctx.messages)
        if ctx.meter:
            msgs.append(Message(sha="", role="user", text=ctx.meter))
        resp = await self._complete_with_recovery(ctx, msgs)
        assistant: dict[str, Any] = {
            "role": "assistant",
            "text": resp.text,
            "reasoning_items": list(resp.reasoning_items),
            "usage": resp.usage.as_dict(),
        }
        messages = [assistant]
        event: dict[str, Any] = {"usage": resp.usage.as_dict()}
        idle_reason = "turn_done"
        wants_idle = False
        if calls := resp.calls:
            idle_reason = "idle"
            self._no_bash_streak.pop(ctx.agent_id, None)
            assistant["tool_calls"] = []
            for i, raw in enumerate(calls):
                tc = bash_call({**raw, "id": raw.get("id") or f"call_{i}"})
                if raw.get("invalid") or not tc["input"] or raw.get("name", "bash") != "bash":
                    tc["invalid"] = raw.get("invalid") or "expected bash with a command"
                assistant["tool_calls"].append(tc)
                messages.append(await self._run_tool(ctx, tc))
            event["tool_calls"] = [tc.get("command", "")[:120] for tc in assistant["tool_calls"]]
        elif resp.incomplete:
            messages.append(
                {"role": "user", "text": "[response truncated — continue with a bash tool call]"}
            )
            event["incomplete"] = True
        else:
            streak = self._no_bash_streak.get(ctx.agent_id, 0) + 1
            if self.require_bash and streak < MAX_NO_BASH_STREAK:
                self._no_bash_streak[ctx.agent_id] = streak
                messages.append({"role": "user", "text": NO_BASH_NUDGE})
                event["no_bash"] = True
            else:
                self._no_bash_streak.pop(ctx.agent_id, None)
                wants_idle = True
                idle_reason = "no_bash_limit" if self.require_bash else "idle"
                event["text"] = resp.text[:200]

        return TurnResult(
            text=resp.text,
            usage=resp.usage,
            messages=tuple(messages),
            wants_idle=wants_idle,
            idle_reason=idle_reason,
            event_data=event,
        )
