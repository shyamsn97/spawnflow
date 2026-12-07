"""Embedded SQLite store (``<run_dir>/graph.db``) for Format v9 graphs.

Storage rules:
- ``nodes`` and ``edges`` are write-once (insert-only) during normal saves.
- ``annotations`` holds per-node/per-root ``metadata`` (latest wins).
- Explicit rewrites (``save(..., rewrite=True)``) replace affected roots in place.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rlmflow.graph.config import RECURSE, transform_argument
from rlmflow.graph.nodes import LLMUsage

BLOB_THRESHOLD_BYTES = 64 * 1024
BLOB_REF_KEY = "$rlmflow_blob"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agents (
    root_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    status TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    committed_nodes INTEGER NOT NULL DEFAULT 0,
    last_seq INTEGER NOT NULL,
    last_turn_index INTEGER,
    error_count INTEGER NOT NULL,
    usage TEXT NOT NULL,
    usage_turns INTEGER NOT NULL DEFAULT 0,
    cost_turns INTEGER NOT NULL DEFAULT 0,
    record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    root_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    id TEXT UNIQUE NOT NULL,
    seq INTEGER NOT NULL,
    record TEXT NOT NULL,
    PRIMARY KEY (root_id, idx)
);
CREATE TABLE IF NOT EXISTS pending (
    root_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    record TEXT NOT NULL,
    PRIMARY KEY (root_id, idx)
);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    source_root TEXT NOT NULL,
    target_root TEXT NOT NULL,
    seq INTEGER NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS annotations (
    target_id TEXT PRIMARY KEY,
    metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blobs (
    digest TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    data BLOB NOT NULL
);
"""


@dataclass(slots=True)
class AgentSummary:
    """Lightweight manifest summary for one ``AgentRoot`` (kept in RAM without loading its chain)."""

    root_id: str
    status: str = "running"
    node_count: int = 1
    last_seq: int = -1
    last_turn_index: int | None = None
    error_count: int = 0
    usage: LLMUsage | None = None
    usage_turns: int = 0
    cost_turns: int = 0
    committed_nodes: int = 0

    def copy(self) -> AgentSummary:
        u = self.usage or LLMUsage()
        return AgentSummary(
            root_id=self.root_id,
            status=self.status,
            node_count=self.node_count,
            last_seq=self.last_seq,
            last_turn_index=self.last_turn_index,
            error_count=self.error_count,
            usage=LLMUsage(u.input_tokens, u.output_tokens, u.reasoning_tokens, u.cost_usd),
            usage_turns=self.usage_turns,
            cost_turns=self.cost_turns,
            committed_nodes=self.committed_nodes,
        )


class GraphStore:
    """SQLite-backed storage engine for one run directory (``graph.db``)."""

    def __init__(self, path: str | Path, *, create: bool = True, readonly: bool = False) -> None:
        self.path = Path(path).resolve()
        self.db_path = self.path / "graph.db"
        self.readonly = readonly
        if create and not readonly:
            self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if readonly:
            uri = f"file:{quote(str(self.db_path))}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            if create:
                self.conn.executescript(_SCHEMA)
        self._pending_blobs: dict[str, tuple[int, bytes]] = {}
        #: digest -> decoded immutable str, so shared large inputs share one str in RAM.
        self._blob_cache: dict[str, str] = {}

    def close(self) -> None:
        with self._lock:
            self._blob_cache.clear()
            if getattr(self, "conn", None) is not None:
                self.conn.close()
                self.conn = None  # type: ignore[assignment]

    def __del__(self) -> None:
        try:
            self.close()
        except sqlite3.Error:
            pass

    def clear_blob_cache(self) -> None:
        with self._lock:
            self._blob_cache.clear()

    @contextmanager
    def transaction(self, *, attach_src: GraphStore | None = None) -> Iterator[None]:
        """Run a single atomic SQLite commit, optionally attaching ``attach_src`` as ``src_db``."""
        with self._lock:
            attached = attach_src is not None and attach_src.conn is not None
            if attached:
                assert attach_src is not None
                self.conn.execute("ATTACH DATABASE ? AS src_db", (str(attach_src.db_path),))
            try:
                with self.conn:
                    yield
            finally:
                if attached:
                    try:
                        self.conn.execute("DETACH DATABASE src_db")
                    except sqlite3.Error:
                        pass

    # -- transparent string dedup on the JSON boundary ------------------------

    def encode_record(self, record: dict[str, Any]) -> str:
        """Serialize ``record`` to JSON, deduplicating strings >= 64 KB into ``blobs``."""

        def dedup(_path: str, item: Any) -> Any:
            if not isinstance(item, str):
                return RECURSE
            if len(item) < BLOB_THRESHOLD_BYTES // 4:
                return item
            raw = item.encode("utf-8")
            if len(raw) < BLOB_THRESHOLD_BYTES:
                return item
            digest = hashlib.sha256(raw).hexdigest()
            self._pending_blobs.setdefault(digest, (len(raw), raw))
            self._blob_cache.setdefault(digest, item)
            return {BLOB_REF_KEY: digest, "bytes": len(raw)}

        encoded = transform_argument(record, dedup, path="")
        return json.dumps(encoded, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    def decode_record(self, raw_json: str) -> dict[str, Any]:
        """Parse a stored JSON record, restoring any deduplicated blob strings."""
        record = json.loads(raw_json)
        if BLOB_REF_KEY not in raw_json:
            return record

        def restore(_path: str, item: Any) -> Any:
            if isinstance(item, dict) and set(item) == {BLOB_REF_KEY, "bytes"}:
                return self._read_blob(str(item[BLOB_REF_KEY]), int(item["bytes"]))
            return RECURSE

        return transform_argument(record, restore, path="")

    def _read_blob(self, digest: str, expected_bytes: int) -> str:
        with self._lock:
            if (cached := self._blob_cache.get(digest)) is not None:
                return cached
            if len(digest) != 64:
                raise ValueError(f"invalid blob digest {digest!r}")
            row = self.conn.execute("SELECT data FROM blobs WHERE digest = ?", (digest,)).fetchone()
            if row is None:
                raise ValueError(f"missing blob {digest}")
            raw: bytes = row[0]
            if len(raw) != expected_bytes or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"blob {digest} failed integrity validation")
            text = raw.decode("utf-8")
            self._blob_cache[digest] = text
            return text

    def flush_blobs(self) -> None:
        with self._lock:
            if not self._pending_blobs:
                return
            self.conn.executemany(
                "INSERT OR IGNORE INTO blobs (digest, size, data) VALUES (?, ?, ?)",
                [(d, size, raw) for d, (size, raw) in self._pending_blobs.items()],
            )
            self._pending_blobs.clear()

    # -- table operations -----------------------------------------------------

    def clear_graph_tables(self) -> None:
        with self._lock:
            for table in ("meta", "agents", "nodes", "pending", "edges", "annotations"):
                self.conn.execute(f"DELETE FROM {table}")

    def copy_from_attached(self, unloaded: list[tuple[str, int, int]]) -> dict[str, int]:
        """Copy blobs, unloaded nodes, pending tails, and annotations from ``src_db`` in SQL.

        For each ``(root_id, committed, total)``, copies indexes ``[0, total)``. A
        writer may have finished part of the tail since this graph loaded, so
        finished rows come from ``src_db.nodes`` and the rest from
        ``src_db.pending``. Returns, per root with a tail, how many tail rows were
        copied as finished nodes (the caller adds them to ``committed_nodes``).
        """
        finished_by_root: dict[str, int] = {}
        with self._lock:
            self.conn.execute("INSERT OR IGNORE INTO blobs SELECT * FROM src_db.blobs")
            for rid, committed, total in unloaded:
                if total > committed:
                    # ``nodes`` holds a contiguous prefix per root, so count is enough.
                    have = self.conn.execute(
                        "SELECT COUNT(*) FROM src_db.nodes WHERE root_id = ? AND idx >= ? "
                        "AND idx < ?",
                        (rid, committed, total),
                    ).fetchone()[0]
                    finished_by_root[rid] = int(have)
                    committed += int(have)
                self.conn.execute(
                    "INSERT INTO nodes (root_id, idx, id, seq, record) "
                    "SELECT root_id, idx, id, seq, record FROM src_db.nodes "
                    "WHERE root_id = ? AND idx < ?",
                    (rid, committed),
                )
                self.conn.execute(
                    "INSERT OR REPLACE INTO annotations (target_id, metadata) "
                    "SELECT a.target_id, a.metadata FROM src_db.annotations a "
                    "JOIN src_db.nodes n ON a.target_id = n.id "
                    "WHERE n.root_id = ? AND n.idx < ?",
                    (rid, committed),
                )
                if total > committed:
                    self.conn.execute(
                        "INSERT INTO pending (root_id, idx, id, seq, record) "
                        "SELECT root_id, idx, id, seq, record FROM src_db.pending "
                        "WHERE root_id = ? AND idx >= ? AND idx < ?",
                        (rid, committed, total),
                    )
                    self.conn.execute(
                        "INSERT OR REPLACE INTO annotations (target_id, metadata) "
                        "SELECT a.target_id, a.metadata FROM src_db.annotations a "
                        "JOIN src_db.pending p ON a.target_id = p.id "
                        "WHERE p.root_id = ? AND p.idx >= ? AND p.idx < ?",
                        (rid, committed, total),
                    )
        return finished_by_root

    def delete_agent(self, root_id: str) -> None:
        """Remove ``root_id``, its nodes, pending tail, and annotations (``rewrite=True``)."""
        with self._lock:
            self.conn.execute(
                "DELETE FROM annotations WHERE target_id IN "
                "(SELECT id FROM nodes WHERE root_id = ? "
                " UNION SELECT id FROM pending WHERE root_id = ?)",
                (root_id, root_id),
            )
            self.conn.execute("DELETE FROM nodes WHERE root_id = ?", (root_id,))
            self.conn.execute("DELETE FROM pending WHERE root_id = ?", (root_id,))
            self.conn.execute("DELETE FROM agents WHERE root_id = ?", (root_id,))

    def delete_agent_nodes(self, root_id: str) -> None:
        """Delete all committed and pending rows for ``root_id`` (used only with ``rewrite=True``)."""
        with self._lock:
            self.conn.execute("DELETE FROM nodes WHERE root_id = ?", (root_id,))
            self.conn.execute("DELETE FROM pending WHERE root_id = ?", (root_id,))

    def insert_nodes(self, rows: list[tuple[str, str, int, int, dict[str, Any]]]) -> None:
        """Insert-only write of new finished node rows (``(id, root_id, idx, seq, record)``)."""
        with self._lock:
            if rows:
                self.conn.executemany(
                    "INSERT INTO nodes (root_id, idx, id, seq, record) VALUES (?, ?, ?, ?, ?)",
                    [
                        (rid, idx, nid, seq, self.encode_record(rec))
                        for nid, rid, idx, seq, rec in rows
                    ],
                )

    def replace_pending(
        self, root_id: str, rows: list[tuple[str, str, int, int, dict[str, Any]]]
    ) -> None:
        """Replace ``root_id``'s unfinished tail in ``pending``."""
        with self._lock:
            self.conn.execute("DELETE FROM pending WHERE root_id = ?", (root_id,))
            if rows:
                self.conn.executemany(
                    "INSERT INTO pending (root_id, idx, id, seq, record) VALUES (?, ?, ?, ?, ?)",
                    [
                        (rid, idx, nid, seq, self.encode_record(rec))
                        for nid, rid, idx, seq, rec in rows
                    ],
                )

    def read_pending(self, root_id: str) -> list[tuple[int, dict[str, Any]]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT idx, record FROM pending WHERE root_id = ? ORDER BY idx",
                (root_id,),
            ).fetchall()
            return [(idx, self.decode_record(raw)) for idx, raw in rows]

    def upsert_agent(
        self,
        root_id: str,
        seq: int,
        summary: AgentSummary,
        record: dict[str, Any],
    ) -> None:
        u = summary.usage or LLMUsage()
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO agents "
                "(root_id, seq, status, node_count, committed_nodes, last_seq, last_turn_index, "
                "error_count, usage, usage_turns, cost_turns, record) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    root_id,
                    seq,
                    summary.status,
                    summary.node_count,
                    summary.committed_nodes,
                    summary.last_seq,
                    summary.last_turn_index,
                    summary.error_count,
                    json.dumps(
                        {
                            "input_tokens": u.input_tokens,
                            "output_tokens": u.output_tokens,
                            "reasoning_tokens": u.reasoning_tokens,
                            "cost_usd": u.cost_usd,
                        }
                    ),
                    summary.usage_turns,
                    summary.cost_turns,
                    self.encode_record(record),
                ),
            )

    def replace_edges(self, rows: list[tuple[str, str, str, str, str, str, int, str]]) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM edges")
            self.insert_edges(rows)

    def insert_edges(self, rows: list[tuple[str, str, str, str, str, str, int, str]]) -> None:
        with self._lock:
            if rows:
                self.conn.executemany(
                    "INSERT INTO edges "
                    "(id, kind, source, target, source_root, target_root, seq, data) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )

    def delete_edges(self, edge_ids: Iterable[str]) -> None:
        ids = [(eid,) for eid in edge_ids]
        with self._lock:
            if ids:
                self.conn.executemany("DELETE FROM edges WHERE id = ?", ids)

    def upsert_annotations(self, items: list[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            if items:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO annotations (target_id, metadata) VALUES (?, ?)",
                    [(tid, self.encode_record(meta)) for tid, meta in items],
                )

    def delete_annotations(self, target_ids: Iterable[str]) -> None:
        ids = [(tid,) for tid in target_ids]
        with self._lock:
            if ids:
                self.conn.executemany("DELETE FROM annotations WHERE target_id = ?", ids)

    def read_annotations(self, target_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(target_ids)
        if not ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            # Chunk queries to stay well below SQLite's bind parameter limit.
            for start in range(0, len(ids), 500):
                batch = ids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = self.conn.execute(
                    f"SELECT target_id, metadata FROM annotations WHERE target_id IN ({placeholders})",
                    batch,
                ).fetchall()
                for tid, raw in rows:
                    out[str(tid)] = self.decode_record(raw)
        return out

    def write_meta(self, items: list[tuple[str, str]]) -> None:
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", items)

    def read_meta(self) -> dict[str, str]:
        with self._lock:
            return dict(self.conn.execute("SELECT key, value FROM meta").fetchall())

    def read_agents(self) -> list[tuple[Any, ...]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT root_id, status, node_count, committed_nodes, last_seq, last_turn_index, "
                "error_count, usage, usage_turns, cost_turns, record "
                "FROM agents ORDER BY seq"
            ).fetchall()
            return [(*row[:-1], self.decode_record(row[-1])) for row in rows]

    def read_edges(self) -> list[tuple[Any, ...]]:
        with self._lock:
            return self.conn.execute(
                "SELECT id, kind, source, target, source_root, target_root, seq, data "
                "FROM edges ORDER BY seq"
            ).fetchall()

    def find_dangling_edge(self) -> tuple[str, str, str] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, source, target FROM edges "
                "WHERE (source NOT IN (SELECT id FROM nodes) "
                "       AND source NOT IN (SELECT id FROM pending)) "
                "   OR (target NOT IN (SELECT id FROM nodes) "
                "       AND target NOT IN (SELECT id FROM pending)) "
                "LIMIT 1"
            ).fetchone()
            return (str(row[0]), str(row[1]), str(row[2])) if row is not None else None

    def locate_node(self, node_id: str) -> tuple[str, int] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT root_id, idx FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()
            if row is not None:
                return (str(row[0]), int(row[1]))
            row = self.conn.execute(
                "SELECT root_id, idx FROM pending WHERE id = ?", (node_id,)
            ).fetchone()
            return (str(row[0]), int(row[1])) if row is not None else None

    def locate_node_root(self, node_id: str) -> str | None:
        found = self.locate_node(node_id)
        return found[0] if found is not None else None

    def read_slice(
        self, root_id: str, start: int, stop: int | None
    ) -> list[tuple[int, dict[str, Any]]]:
        lo = max(0, start)
        with self._lock:
            if stop is None:
                rows = self.conn.execute(
                    "SELECT idx, record FROM nodes WHERE root_id = ? AND idx >= ? ORDER BY idx",
                    (root_id, lo),
                ).fetchall()
            else:
                if stop <= lo:
                    return []
                rows = self.conn.execute(
                    "SELECT idx, record FROM nodes "
                    "WHERE root_id = ? AND idx >= ? AND idx < ? ORDER BY idx",
                    (root_id, lo, stop),
                ).fetchall()
            return [(idx, self.decode_record(raw)) for idx, raw in rows]


__all__ = [
    "BLOB_REF_KEY",
    "BLOB_THRESHOLD_BYTES",
    "AgentSummary",
    "GraphStore",
]
