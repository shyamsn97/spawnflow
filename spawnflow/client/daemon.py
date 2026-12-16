"""Discover the shared Engine and manage persistent CLI graph attachments."""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from ..api.protocol import PROTOCOL_VERSION, unpack


def _daemon_home() -> Path:
    return Path(os.environ.get("SPAWNFLOW_DAEMON_HOME", "~/.spawnflow")).expanduser().resolve()


def write_state(path: Path, state: dict[str, Any]) -> None:
    """Atomically publish private discovery or graph metadata, including on replacement."""
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _health(url: str, timeout: float) -> dict[str, Any]:
    response = httpx.get(f"{url}/health", timeout=timeout, trust_env=False)
    response.raise_for_status()
    data = response.json()
    if (
        not isinstance(data, dict)
        or data.get("ok") is not True
        or data.get("protocol") != PROTOCOL_VERSION
        or not isinstance(data.get("pid"), int)
        or not data.get("instance_id")
    ):
        raise RuntimeError(f"Engine at {url} is not ready or has an incompatible protocol")
    return data


def _configured_engine(timeout: float) -> dict[str, Any] | None:
    url = os.environ.get("SPAWNFLOW_ENGINE_URL", "").rstrip("/")
    if not url:
        return None
    token = os.environ.get("SPAWNFLOW_ENGINE_TOKEN")
    if not token:
        raise RuntimeError("SPAWNFLOW_ENGINE_URL requires SPAWNFLOW_ENGINE_TOKEN")
    health = _health(url, timeout)
    return {"url": url, "token": token, "pid": health["pid"], "instance_id": health["instance_id"]}


def _local_engine(home: Path, timeout: float) -> dict[str, Any] | None:
    path = home / "daemon.json"
    try:
        with path.open(encoding="utf-8") as f:
            stat = os.fstat(f.fileno())
            state = json.load(f)
    except FileNotFoundError:
        return None
    pid = state.get("pid") if isinstance(state, dict) else None
    if not isinstance(pid, int) or pid <= 0:
        raise RuntimeError(f"Invalid Engine PID in {path}")
    try:
        os.getpgid(pid)
    except ProcessLookupError:
        return None
    if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise PermissionError(f"Engine discovery file must be owner-only: {path}")
    if not all(state.get(k) for k in ("url", "token", "instance_id")):
        raise RuntimeError(f"Incompatible live Engine in {path}")
    # A busy, unreachable or incompatible live process is never a stale lock.
    health = _health(state["url"], timeout)
    if health["instance_id"] != state["instance_id"] or health["pid"] != pid:
        raise RuntimeError(f"Engine identity does not match {path}")
    return state


def _start_engine(
    home: Path, lock_fd: int, host: str, port: int, deadline: float
) -> dict[str, Any]:
    token = secrets.token_urlsafe(32)
    instance = secrets.token_hex(16)
    env = {
        **os.environ,
        "SPAWNFLOW_ENGINE_TOKEN": token,
        "SPAWNFLOW_ENGINE_INSTANCE": instance,
        "SPAWNFLOW_DAEMON_HOME": str(home),
    }
    for key in (
        "SPAWNFLOW_URL",
        "SPAWNFLOW_GRAPH",
        "SPAWNFLOW_AGENT_ID",
        "SPAWNFLOW_CONTROLLER",
        "SPAWNFLOW_LEASE",
        "SPAWNFLOW_AUTO_CAPTURE",
    ):
        env.pop(key, None)
    log = home / "daemon.log"
    with os.fdopen(os.open(log, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "ab") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "spawnflow.api.app", "--host", host, "--port", str(port)],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            env=env,
            start_new_session=True,
            # Retain the lock even if the launching client exits before publication.
            pass_fds=(lock_fd,),
        )
    threading.Thread(target=proc.wait, daemon=True).start()
    while (remaining := deadline - time.monotonic()) > 0:
        if proc.poll() is not None:
            raise RuntimeError(f"Engine exited during startup ({proc.returncode}); see {log}")
        try:
            state = _local_engine(home, remaining)
        except httpx.ConnectError:
            # Uvicorn can finish lifespan startup just before accepting connections.
            state = None
        if state:
            if (state["pid"], state["instance_id"], state["token"]) != (proc.pid, instance, token):
                raise RuntimeError(f"Unexpected Engine published state in {home}")
            return state
        time.sleep(min(0.05, remaining))
    raise TimeoutError(f"Timed out waiting for Engine readiness; see {log}")


def ensure_engine(
    *, host: str = "127.0.0.1", port: int = 0, timeout: float = 10.0
) -> dict[str, Any]:
    """Return {url, pid, token, instance_id}; start one local Engine only if absent."""
    configured = _configured_engine(timeout)
    if configured:
        return configured

    home = _daemon_home()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    # The child inherits this descriptor. Close (never explicitly unlock) our copy:
    # even a client timing out cannot let a second writer race a slow startup.
    with os.fdopen(
        os.open(home / "daemon.start.lock", os.O_RDWR | os.O_CREAT, 0o600), "r+"
    ) as lock:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                acquired = False
            else:
                acquired = True
            try:
                state = _local_engine(home, remaining)
            except httpx.ConnectError:
                if acquired:
                    raise
                # Another launcher can still be waiting for the listener.
                state = None
            if state:
                addr = urlsplit(state["url"])
                if (port and port != addr.port) or (host != "127.0.0.1" and host != addr.hostname):
                    raise RuntimeError(f"Engine already listening at {state['url']}")
                return state
            if acquired:
                (home / "daemon.json").unlink(missing_ok=True)
                return _start_engine(home, lock.fileno(), host, port, deadline)
            time.sleep(min(0.05, remaining))
    raise TimeoutError(f"Timed out waiting for Engine startup in {home}")


def disclose_snapshot(workdir: Path, graph_dir: Path) -> None:
    print(
        f"spawnflow: snapshotting {workdir.resolve()} (including eligible untracked files) "
        f"into {graph_dir.resolve()}. Opt out with --no-snapshot or "
        "AgentProfile(snapshot_workdir=False).",
        file=sys.stderr,
        flush=True,
    )


def start_daemon(
    graph_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    concurrency: int = 4,
    default_harness_spec: str | None = None,
    workdir: str | Path | None = None,
    snapshot_workdir: bool = True,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Pin a persistent attachment. Return the controller credential only to the caller."""
    graph_dir = graph_dir.resolve()
    graph_dir.mkdir(parents=True, exist_ok=True)
    workspace = Path(workdir or Path.cwd()).resolve()
    if snapshot_workdir:
        disclose_snapshot(workspace, graph_dir)
    engine = ensure_engine(host=host, port=port, timeout=timeout)
    response = httpx.post(
        f"{engine['url']}/graphs",
        headers={"Authorization": f"Bearer {engine['token']}"},
        json={
            "path": str(graph_dir),
            "workdir": str(workspace),
            "snapshot_workdir": snapshot_workdir,
            "pin": True,
            "concurrency": concurrency,
            "default_harness": default_harness_spec,
        },
        timeout=timeout,
        trust_env=False,
    )
    graph = unpack(response)
    meta = {
        "pid": engine["pid"],
        "daemon_url": engine["url"],
        "instance_id": engine["instance_id"],
        "graph_id": graph["graph_id"],
        "url": graph["url"],
        "graph_dir": graph["graph_dir"],
        "root_agent_id": graph["root_agent_id"],
    }
    write_state(graph_dir / ".daemon.json", meta)
    return {**meta, "controller": graph["controller"]}


def stop_daemon(graph_dir: Path, *, timeout: float = 5.0) -> bool:
    """Release the CLI pin only. Never start or shut down an Engine on `down`."""
    path = graph_dir.resolve() / ".daemon.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    if not isinstance(meta, dict) or not meta.get("graph_id"):
        return False
    engine = _configured_engine(timeout) or _local_engine(_daemon_home(), timeout)
    if not engine or meta.get("instance_id") != engine["instance_id"]:
        return False
    # Never send an administrative token to a URL read from the graph.
    response = httpx.delete(
        f"{engine['url']}/graphs/{quote(meta['graph_id'], safe='')}",
        params={"pin": "true"},
        headers={"Authorization": f"Bearer {engine['token']}"},
        timeout=timeout,
        trust_env=False,
    )
    if response.status_code != 404:
        response.raise_for_status()
    path.unlink(missing_ok=True)
    return response.status_code != 404


def format_exports(meta: dict[str, Any]) -> str:
    """Shell exports suitable for `eval "$(spawnflow up ./runs/foo)"`."""
    return "\n".join(
        [
            f"export SPAWNFLOW_URL={shlex.quote(str(meta['url']))}",
            f"export SPAWNFLOW_AGENT_ID={shlex.quote(str(meta['root_agent_id']))}",
            f"export SPAWNFLOW_GRAPH={shlex.quote(str(meta['graph_dir']))}",
            f"export SPAWNFLOW_CONTROLLER={shlex.quote(str(meta['controller']))}",
        ]
    )
