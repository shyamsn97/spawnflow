"""Single `bash` tool definition and async runners (`LocalBashRunner`, `DockerBashRunner`)."""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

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


def ensure_cli_shim(bin_dir: Path) -> Path:
    """Create a portable, stdlib-only `spawnflow` executable (works locally, in Docker, and on Modal)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "spawnflow"
    client_src = (Path(__file__).resolve().parent / "client.py").read_text(encoding="utf-8")
    script = "#!/usr/bin/env python3\n" + client_src
    if not shim.exists() or shim.read_text(encoding="utf-8") != script:
        shim.write_text(script, encoding="utf-8")
        shim.chmod(0o755)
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
        run_env = dict(os.environ)
        if env:
            run_env.update(env)
        if bin_dir is not None:
            run_env["PATH"] = f"{bin_dir}:{run_env.get('PATH', '')}"
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=str(workdir),
            env=run_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            raw_out, _ = await asyncio.wait_for(
                proc.communicate(), timeout=max(1.0, float(timeout))
            )
            exit_code = proc.returncode if proc.returncode is not None else 0
        except TimeoutError:
            timed_out = True
            exit_code = 124
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raw_out, _ = await proc.communicate()

        return _finalize_output(
            raw_out, exit_code, timed_out, timeout, workdir, self.max_output_chars
        )


class DockerBashRunner:
    """Runs `bash -c <command>` inside a Docker container with bind-mounted workspace & `rlm` shim."""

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
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            raw_out, _ = await asyncio.wait_for(
                proc.communicate(), timeout=max(1.0, float(timeout))
            )
            exit_code = proc.returncode if proc.returncode is not None else 0
        except TimeoutError:
            timed_out = True
            exit_code = 124
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raw_out, _ = await proc.communicate()

        return _finalize_output(
            raw_out, exit_code, timed_out, timeout, workdir, self.max_output_chars
        )
