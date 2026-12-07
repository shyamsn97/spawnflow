"""Lock-free content-addressed filesystem store (`objects/`, `agents/`, `kv/`, `events.jsonl`)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

SKIP_DIRS = frozenset(
    {
        ".spawnflow",
        ".rlm",
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
    }
)
MAX_FILE_BYTES = 1024 * 1024  # 1 MB per snapshotted file


def uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _clean_kv_key(key: str) -> str:
    cleaned = key.lstrip("/")
    parts = [p for p in cleaned.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ValueError(f"invalid kv key {key!r}")
    return "/".join(parts)


class ObjectStore:
    """Lock-free Git-like store: immutable `objects/`, per-agent `agents/`, hierarchical `kv/`, `events.jsonl`."""

    def __init__(self, root: str | Path, *, readonly: bool = False) -> None:
        self.root = Path(root)
        self.readonly = readonly
        self.objects_dir = self.root / "objects"
        self.agents_dir = self.root / "agents"
        self.kv_dir = self.root / "kv"
        self.workdirs_dir = self.root / "workdirs"
        self.events_path = self.root / "events.jsonl"
        self._stat_cache: dict[str, tuple[int, int, str]] = {}
        if not readonly:
            for d in (self.objects_dir, self.agents_dir, self.kv_dir, self.workdirs_dir):
                d.mkdir(parents=True, exist_ok=True)

    def _rw(self) -> None:
        if self.readonly:
            raise PermissionError(f"Store at {self.root} was opened with readonly=True")

    def _obj_path(self, sha: str) -> Path:
        return self.objects_dir / sha[:2] / sha[2:]

    # ---- immutable objects (`blob`, `message`, `tree`, `snapshot`) ----

    def put_bytes(self, data: bytes) -> str:
        self._rw()
        sha = hashlib.sha256(data).hexdigest()
        path = self._obj_path(sha)
        if not path.exists():
            _atomic_write(path, zlib.compress(data, level=1))
        return sha

    def get_bytes(self, sha: str) -> bytes:
        path = self._obj_path(sha)
        if not path.exists():
            raise KeyError(f"missing object {sha}")
        return zlib.decompress(path.read_bytes())

    def put_obj(self, kind: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"_kind": kind, **payload}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return self.put_bytes(raw)

    def get_obj(self, sha: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(sha).decode("utf-8"))

    # ---- workspace snapshots (pure blobs, zero git) ----

    def snapshot_dir(self, workdir: Path) -> str:
        self._rw()
        files: dict[str, str] = {}
        if workdir.exists():
            for p in workdir.rglob("*"):
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(workdir)
                if any(part in SKIP_DIRS for part in rel.parts):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size > MAX_FILE_BYTES:
                    continue
                key = str(p)
                cached = self._stat_cache.get(key)
                if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                    sha = cached[2]
                else:
                    sha = self.put_bytes(p.read_bytes())
                    self._stat_cache[key] = (st.st_mtime_ns, st.st_size, sha)
                files[rel.as_posix()] = sha
        return self.put_obj("tree", {"files": files})

    def read_tree(self, tree_sha: str) -> dict[str, str]:
        return dict(self.get_obj(tree_sha).get("files", {}))

    def restore_tree(self, tree_sha: str, dst: Path) -> None:
        files = self.read_tree(tree_sha)
        dst.mkdir(parents=True, exist_ok=True)
        for existing in list(dst.rglob("*")):
            if not existing.is_file():
                continue
            rel = existing.relative_to(dst)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            if rel.as_posix() not in files:
                existing.unlink(missing_ok=True)
        for rel_str, blob_sha in files.items():
            target = dst / rel_str
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.get_bytes(blob_sha))

    # ---- per-agent pointers (1 atomic JSON file per agent) ----

    def write_agent(self, agent_id: str, data: dict[str, Any]) -> None:
        self._rw()
        raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write(self.agents_dir / f"{agent_id}.json", raw)

    def read_agent(self, agent_id: str) -> dict[str, Any]:
        path = self.agents_dir / f"{agent_id}.json"
        if not path.exists():
            raise KeyError(f"unknown agent {agent_id!r}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_agents(self) -> list[dict[str, Any]]:
        if not self.agents_dir.exists():
            return []
        agents: list[dict[str, Any]] = []
        for p in self.agents_dir.glob("*.json"):
            try:
                agents.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        agents.sort(key=lambda r: (r.get("created_at", 0.0), r.get("id", "")))
        return agents

    # ---- hierarchical KV (`kv/<prefix>/<key>.json`) ----

    def _kv_path(self, key: str) -> Path:
        cleaned = _clean_kv_key(key)
        if not cleaned:
            raise ValueError("kv key cannot be empty")
        return self.kv_dir / f"{cleaned}.json"

    def put_kv(
        self,
        key: str,
        value: str,
        *,
        if_absent: bool = False,
        author: str | None = None,
    ) -> tuple[str, bool, float]:
        self._rw()
        ts = time.time()
        if not key or key.endswith("/"):
            prefix = _clean_kv_key(key)
            auto_leaf = f"{int(ts * 1_000_000):016d}_{uid('k')}"
            final_key = f"{prefix}/{auto_leaf}" if prefix else auto_leaf
        else:
            final_key = _clean_kv_key(key)

        path = self._kv_path(final_key)
        record = {"key": final_key, "value": value, "author": author, "ts": ts}
        raw = json.dumps(record, sort_keys=True).encode("utf-8")

        if if_absent:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return final_key, False, ts
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return final_key, True, ts

        _atomic_write(path, raw)
        return final_key, True, ts

    def get_kv(self, key: str) -> dict[str, Any] | None:
        cleaned = _clean_kv_key(key)
        if not cleaned:
            return None
        path = self.kv_dir / f"{cleaned}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def list_kv(self, prefix: str = "", *, after_ts: float = 0.0) -> list[dict[str, Any]]:
        if not self.kv_dir.exists():
            return []
        clean_prefix = _clean_kv_key(prefix)
        base = self.kv_dir / clean_prefix if clean_prefix else self.kv_dir
        candidates: list[Path] = []
        if base.is_dir():
            candidates = list(base.rglob("*.json"))
        elif clean_prefix:
            # Support partial prefix match (e.g. "tasks/t" matching "tasks/t1.json")
            parent = base.parent
            if parent.is_dir():
                candidates = [p for p in parent.rglob("*.json") if not p.name.startswith(".tmp_")]
        out: list[dict[str, Any]] = []
        for p in candidates:
            if p.name.startswith(".tmp_"):
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            k = str(rec.get("key", ""))
            if clean_prefix and not (
                k == clean_prefix or k.startswith(clean_prefix + "/") or k.startswith(clean_prefix)
            ):
                continue
            if float(rec.get("ts", 0.0)) <= after_ts:
                continue
            out.append(rec)
        out.sort(key=lambda r: (float(r.get("ts", 0.0)), str(r.get("key", ""))))
        return out

    # ---- lightweight pointer-only event journal (`events.jsonl`) ----

    def append_event(self, record: dict[str, Any]) -> None:
        self._rw()
        line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def read_events(self, *, after_seq: int = 0) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.events_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if int(rec.get("seq", 0)) > after_seq:
                    out.append(rec)
        return out
