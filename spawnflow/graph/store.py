"""Content-addressed filesystem store with a single writer per graph directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, BinaryIO

from . import git
from .git import EMPTY_TREE_SHA as EMPTY_TREE_SHA
from .git import MAX_FILE_BYTES as MAX_FILE_BYTES
from .git import SKIP_DIRS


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


def _write(method: Callable) -> Callable:
    """Also guard direct store writes outside a Graph transition."""

    @wraps(method)
    def guarded(self: ObjectStore, *args: Any, **kwargs: Any) -> Any:
        with self._writing():
            return method(self, *args, **kwargs)

    return guarded


class ObjectStore:
    """Git-like store: immutable `objects/`, per-agent `agents/`, hierarchical `kv/`, `events.jsonl`."""

    def __init__(self, root: str | Path, *, readonly: bool = False) -> None:
        # Keep the lock and all graph files on the same directory after chdir/symlink changes.
        self.root = Path(root).resolve()
        self.readonly = readonly
        self._bound = False
        self._lock = threading.RLock()
        self._writer: BinaryIO | None = None
        self._writer_pid: int | None = None
        self._revision = b""
        self.objects_dir = self.root / "objects"
        self.agents_dir = self.root / "agents"
        self.kv_dir = self.root / "kv"
        self.workdirs_dir = self.root / "workdirs"
        self.git_dir = self.root / "git"
        self.events_path = self.root / "events.jsonl"
        if not readonly:
            for d in (self.objects_dir, self.agents_dir, self.kv_dir, self.workdirs_dir):
                d.mkdir(parents=True, exist_ok=True)

    def _rw(self) -> None:
        if self.readonly:
            raise PermissionError(f"Store at {self.root} was opened with readonly=True")
        if self._bound:
            raise PermissionError("Direct writes are disabled while the graph is bound")
        if self._writer is not None and self._writer_pid != os.getpid():
            raise RuntimeError("Cannot use a writer inherited from another process")

    def _acquire_writer(self) -> bytes:
        """Lock a stable inode; rotate its revision *before* any writes, even if we crash."""
        import fcntl

        self._rw()
        if self._writer is not None:
            raise RuntimeError("Graph already has a writer")
        path = self.root / ".writer.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        writer = os.fdopen(fd, "r+b", buffering=0)
        try:
            try:
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Graph at {self.root} is locked by another writer") from exc
            previous = writer.read(16)
            self._revision = uuid.uuid4().bytes
            writer.seek(0)
            if writer.write(self._revision) != len(self._revision):
                raise OSError("Incomplete graph writer revision")
        except BaseException:
            writer.close()
            raise
        self._writer = writer
        self._writer_pid = os.getpid()
        return previous

    def _release_writer(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            self._writer_pid = None

    @contextmanager
    def _writing(self) -> Iterator[bytes]:
        """Nest store operations inside one offline transition or a lifetime writer."""
        with self._lock:
            self._rw()
            if self._writer is not None:
                yield self._revision
                return
            previous = self._acquire_writer()
            try:
                yield previous
            finally:
                self._release_writer()

    def _obj_path(self, sha: str) -> Path:
        return self.objects_dir / sha[:2] / sha[2:]

    # ---- immutable objects (`blob`, `message`, `tree`, `snapshot`) ----

    @_write
    def put_bytes(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        path = self._obj_path(sha)
        if not path.exists():
            _atomic_write(path, zlib.compress(data, level=1))
        return sha

    def get_bytes(self, sha: str) -> bytes:
        path = self._obj_path(sha)
        if path.exists():
            return zlib.decompress(path.read_bytes())
        if len(sha) == 40 and (self.git_dir / "HEAD").is_file():
            return git.read_blob(self.git_dir, sha)
        raise KeyError(f"missing object {sha}")

    def put_obj(self, kind: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"_kind": kind, **payload}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return self.put_bytes(raw)

    def get_obj(self, sha: str) -> dict[str, Any]:
        return json.loads(self.get_bytes(sha).decode("utf-8"))

    def verified_bytes(self, sha: str) -> bytes:
        """Check an immutable reference before publishing it in another store."""
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"Invalid object ID: {sha!r}")
        data = self.get_bytes(sha)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Corrupt object: {sha}")
        return data

    @_write
    def snapshot_records(self, records: dict) -> tuple[dict[str, str], dict[str, str]]:
        """Freeze mutable files by content. Unlike interactive lists, never skip bad files."""
        agents, kv = {}, {}
        for path in self.agents_dir.glob("*.json"):
            raw = path.read_bytes()
            record = json.loads(raw)
            if record["id"] != path.stem or record != records.get(path.stem):
                raise ValueError(f"Inconsistent agent record: {path}")
            agents[path.stem] = self.put_bytes(raw)
        if agents.keys() != records.keys():
            raise ValueError("Missing agent records")
        for path in self.kv_dir.rglob("*.json"):
            raw = path.read_bytes()
            entry = json.loads(raw)
            if self._kv_path(entry["key"]) != path or not {"value", "ts"} <= entry.keys():
                raise ValueError(f"Invalid KV entry: {path}")
            kv[entry["key"]] = self.put_bytes(raw)
        return agents, kv

    @_write
    def retain_history(
        self,
        heads: Iterable[str],
        trees: set[str],
        *,
        stop: Iterable[str] = (),
        source: ObjectStore | None = None,
    ) -> None:
        """Pin reachable trees, copying the immutable DAG too when importing a branch."""
        origin = source or self
        seen = set(stop)
        blobs = set()
        roots = set(trees)
        for sha in heads:
            while sha and sha not in seen:
                seen.add(sha)
                data = origin.verified_bytes(sha)
                node = json.loads(data)
                if node.get("_kind") != "snapshot":
                    raise ValueError(f"Not a graph node: {sha}")
                if source is not None:
                    self.put_bytes(data)
                blobs.update(node["message_shas"])
                if tree := node.get("tree_sha"):
                    roots.add(tree)
                sha = node.get("parent")
        git_trees = set()
        for sha in roots:
            if re.fullmatch("[0-9a-f]{40}", sha):
                git_trees.add(sha)
            else:
                data = origin.verified_bytes(sha)
                if source is not None:
                    self.put_bytes(data)
                blobs.update(json.loads(data)["files"].values())
        for sha in blobs:
            if source is not None:
                self.put_bytes(source.verified_bytes(sha))
            elif not self._obj_path(sha).is_file():
                raise KeyError(f"Missing history object: {sha}")
        git.retain(self.git_dir, git_trees, source=source.git_dir if source else None)

    # ---- workspace snapshots (shadow bare git repo at `<run_dir>/git`) ----

    def is_managed_workdir(self, workdir: Path) -> bool:
        try:
            workdir.resolve().relative_to(self.workdirs_dir)
            return True
        except ValueError:
            return False

    def should_snapshot(self, workdir: Path, snapshot_workdir: bool | None) -> bool:
        return (
            self.is_managed_workdir(workdir) if snapshot_workdir is None else bool(snapshot_workdir)
        )

    @_write
    def snapshot_dir(self, workdir: Path) -> str:
        return git.snapshot(self.git_dir, workdir, exclude=self.root)

    def read_tree(self, tree_sha: str) -> dict[str, str]:
        if self._obj_path(tree_sha).exists():
            return dict(self.get_obj(tree_sha).get("files", {}))
        return git.read_tree(self.git_dir, tree_sha)

    @_write
    def restore_tree(self, tree_sha: str, dst: Path) -> None:
        files = self.read_tree(tree_sha)
        dst.mkdir(parents=True, exist_ok=True)
        for root_str, dirnames, filenames in os.walk(dst):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            root_path = Path(root_str)
            for name in filenames:
                existing = root_path / name
                rel = existing.relative_to(dst).as_posix()
                if rel not in files:
                    existing.unlink(missing_ok=True)
        if not files:
            return
        if self._obj_path(tree_sha).exists():
            for rel_str, blob_sha in files.items():
                target = dst / rel_str
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.get_bytes(blob_sha))
            return
        git.restore(self.git_dir, tree_sha, dst)

    # ---- per-agent pointers (1 atomic JSON file per agent) ----

    def _agent_path(self, agent_id: str) -> Path:
        if Path(agent_id).name != agent_id or not agent_id:
            raise KeyError(f"invalid agent id {agent_id!r}")
        return self.agents_dir / f"{agent_id}.json"

    @_write
    def write_agent(self, agent_id: str, data: dict[str, Any]) -> None:
        raw = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write(self._agent_path(agent_id), raw)

    def read_agent(self, agent_id: str) -> dict[str, Any]:
        path = self._agent_path(agent_id)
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

    @_write
    def put_kv(
        self,
        key: str,
        value: str,
        *,
        if_absent: bool = False,
        author: str | None = None,
    ) -> tuple[str, bool, float]:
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

    def journal_prefix(self, length: int | None = None) -> bytes:
        if not self.events_path.exists() and not length:
            return b""
        with self.events_path.open("rb") as f:
            return f.read(length)

    @_write
    def append_event(self, record: dict[str, Any]) -> None:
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
