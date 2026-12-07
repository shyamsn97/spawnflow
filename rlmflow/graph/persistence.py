"""Graph serialization, lazy chain/slice loading, and save/load orchestration."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rlmflow.graph.config import RECURSE, transform_argument
from rlmflow.graph.graph import Graph, GraphError
from rlmflow.graph.nodes import (
    DONE,
    PASS,
    READY,
    RUNNING,
    SELF,
    AgentRoot,
    Edge,
    LLMUsage,
    Node,
    strict_json,
)
from rlmflow.graph.store import (
    BLOB_REF_KEY,
    BLOB_THRESHOLD_BYTES,
    AgentSummary,
    GraphStore,
)

#: Bumped on any incompatible change. The current format is read, and ``READS``.
FORMAT_VERSION = 9
#: Older formats still read: 7 and 8 (monolithic ``graph.json``).
READS = (7, 8, FORMAT_VERSION)


# -- record serialization -----------------------------------------------------


def node_record(node: Node, *, include_metadata: bool = True) -> dict[str, Any]:
    what = f"node {node.id!r}"
    record: dict[str, Any] = {
        "id": node.id,
        "owner": node.root_id,
        "seq": node.seq,
        "version": node.version,
        "role": node.role,
        "producer": node.producer,
        "text": node.text,
        "input": strict_json(node.input, f"{what} input"),
        "code": node.code,
        "state": node.state,
        "created_at": isoformat(node.created_at),
    }
    if node.calls:
        record["calls"] = strict_json(node.calls, f"{what} calls")
    if node.output:
        record["output"] = node.output
    if node.result is not None:
        record["result"] = strict_json(node.result, f"{what} result")
    if node.error:
        record["error"] = True
    record["data"] = strict_json(node.data, f"{what} data")
    if include_metadata and node.metadata:
        record["metadata"] = strict_json(node.metadata, f"{what} metadata")
    if node.started_at is not None and node.finished_at is not None:
        record["timing"] = {
            "started_at": isoformat(node.started_at),
            "finished_at": isoformat(node.finished_at),
            "duration_ms": round((node.finished_at - node.started_at) * 1000, 3),
        }
    if isinstance(node, AgentRoot):
        record["run"] = {
            "name": node.name,
            "task": node.task,
            "agent": node.agent,
            "arg_descriptions": dict(node.arg_descriptions),
            "repl": node.repl_id,
        }
    return record


def edge_record(edge: Edge) -> dict[str, Any]:
    return {
        "id": edge.id,
        "kind": edge.kind,
        "source": edge.source,
        "target": edge.target,
        "data": dict(edge.data),
        "seq": edge.seq,
    }


def to_records(graph: Graph) -> dict[str, Any]:
    """The graph as one JSON document (materializes any unloaded chains)."""
    return {
        "format": FORMAT_VERSION,
        "id": graph.id,
        "metadata": strict_json(graph.metadata, "graph metadata"),
        "nodes": [node_record(node, include_metadata=True) for node in graph.nodes()],
        "edges": [edge_record(edge) for edge in graph.edges()],
    }


def node_from_record(raw: dict[str, Any], *, graph: Graph) -> Node:
    node_id = _text(raw.get("id"), "node id")
    state = raw.get("state", DONE)
    if state not in (READY, RUNNING, DONE):
        raise ValueError(f"node {node_id} has unknown state {state!r}")
    timing = raw.get("timing") or {}
    data = _dict(raw.get("data"), "node data")
    if "session_id" in data:  # format 7
        data.setdefault("session", data.pop("session_id"))

    fields: dict[str, Any] = dict(
        role=str(raw.get("role") or "user"),
        text=str(raw.get("text") or ""),
        input=_dict(raw.get("input"), "node input"),
        code=str(raw.get("code") or PASS),
        output=str(raw.get("output") or ""),
        result=raw.get("result"),
        error=bool(raw.get("error")),
        state=READY if state == RUNNING else state,
        calls=list(raw.get("calls") or []),
        data=data,
        producer=str(raw.get("producer") or ""),
        metadata=_dict(raw.get("metadata"), "node metadata"),
        id=node_id,
        root_id=_text(raw.get("owner"), f"node {node_id} owner"),
        seq=int(raw.get("seq", -1)),
        version=int(raw.get("version", 0)),
        started_at=_epoch(timing.get("started_at")),
        finished_at=_epoch(timing.get("finished_at")),
        graph=graph,
    )
    if created := _epoch(raw.get("created_at")):
        fields["created_at"] = created

    run = raw.get("run", raw.get("agent"))
    if run is None:
        return Node(**fields)
    run = _dict(run, "run")
    return AgentRoot(
        **fields,
        name=_text(run.get("name"), "run name"),
        task=str(run.get("task") or ""),
        agent=str(run.get("agent", run.get("config")) or "default"),
        arg_descriptions=_dict(run.get("arg_descriptions"), "argument descriptions"),
        repl_id=str(run.get("repl") or node_id),
    )


def from_records(document: dict[str, Any]) -> Graph:
    """Rebuild a graph from ``to_records``; a node that was running is ready to run again."""
    graph = Graph(_text(document.get("id"), "graph id"))
    graph.metadata = _dict(document.get("metadata"), "graph metadata")
    nodes: dict[str, Node] = {}
    for raw in _list(document, "nodes"):
        node = node_from_record(raw, graph=graph)
        if nodes.setdefault(node.id, node) is not node:
            raise GraphError(f"node {node.id!r} appears twice")
    ordered = sorted(nodes.values(), key=lambda n: n.seq)
    for node in ordered:
        if isinstance(node, AgentRoot):
            if node.root_id != node.id:
                raise GraphError(f"agent root {node.id!r} must name itself as root")
            graph._roots[node.id] = node
            graph._chains[node.id] = []
    for node in ordered:
        own = graph._chains.get(node.root_id)
        if own is None:
            raise GraphError(f"node {node.id!r} names missing agent root {node.root_id!r}")
        if not own and node.root_id != node.id:
            raise GraphError(f"node {node.id!r} comes before its agent root {node.root_id!r}")
        own.append(node)
    graph._nodes = {node.id: node for node in ordered}
    graph._node_roots = {node.id: node.root_id for node in ordered}
    for root_id, root in graph._roots.items():
        graph._summaries[root_id] = compute_agent_summary(root, graph._chains[root_id])
    for raw in _list(document, "edges"):
        edge = Edge(
            _text(raw.get("kind"), "edge kind"),
            _text(raw.get("source"), "edge source"),
            _text(raw.get("target"), "edge target"),
            dict(raw.get("data") or {}),
            _text(raw.get("id"), "edge id"),
            int(raw.get("seq", -1)),
        )
        for end in (edge.source, edge.target):
            if end not in graph._nodes:
                raise GraphError(f"edge {edge.id!r} points at missing {end!r}")
        graph._index(edge)
    graph._seq = 1 + max(
        [-1, *(n.seq for n in nodes.values()), *(e.seq for e in graph._edges.values())]
    )
    return graph


def compute_agent_summary(
    root: AgentRoot,
    chain: list[Node],
    *,
    committed_nodes: int = 0,
) -> AgentSummary:
    usage = LLMUsage()
    usage_turns = 0
    cost_turns = 0
    error_count = 0
    last_turn_index: int | None = None
    last_seq = root.seq
    for idx, node in enumerate(chain):
        last_seq = max(last_seq, node.seq)
        if node.error:
            error_count += 1
        if node.ends_turn:
            last_turn_index = idx
        if node.data.get("usage"):
            usage += LLMUsage.of(node.data["usage"])
            usage_turns += 1
        if node.data.get("cost_usd"):
            usage.cost_usd += float(node.data["cost_usd"])
            cost_turns += 1

    if not chain or chain[-1].state != DONE or last_turn_index is None:
        status = "running"
    else:
        turn = chain[last_turn_index]
        if any(node.producer != SELF for node in chain[turn.seen :]):
            status = "running"
        elif turn.terminal:
            status = "done"
        elif turn.idle:
            status = "idle"
        else:
            status = "running"

    return AgentSummary(
        root_id=root.id,
        status=status,
        node_count=len(chain),
        last_seq=last_seq,
        last_turn_index=last_turn_index,
        error_count=error_count,
        usage=usage,
        usage_turns=usage_turns,
        cost_turns=cost_turns,
        committed_nodes=committed_nodes,
    )


# -- lazy chain & slice loading -----------------------------------------------


def _sync_root(root: AgentRoot, parsed: Node) -> None:
    root.text = parsed.text
    root.input = parsed.input
    root.code = parsed.code
    root.output = parsed.output
    root.result = parsed.result
    root.calls = parsed.calls
    root.state = parsed.state
    root.error = parsed.error
    root.data = parsed.data
    root.version = parsed.version
    root.started_at = parsed.started_at
    root.finished_at = parsed.finished_at


def _validate_child_node(parsed: Node, root: AgentRoot) -> None:
    if isinstance(parsed, AgentRoot):
        raise GraphError(f"agent root {parsed.id!r} must name itself as root")
    if parsed.root_id != root.id:
        raise GraphError(f"node {parsed.id!r} names missing agent root {parsed.root_id!r}")
    if parsed.seq < root.seq:
        raise GraphError(f"node {parsed.id!r} comes before its agent root {root.id!r}")


def _read_tail(
    store: GraphStore, root_id: str, committed_nodes: int, node_count: int
) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    """Read the unfinished tail ``[committed_nodes, node_count)`` this graph saw at load.

    A writer may have finished some of those nodes since, moving them from
    ``pending`` into ``nodes``. ``nodes`` rows never change, so take each index
    from ``nodes`` first and from ``pending`` otherwise, stopping at the first
    gap. Returns the rows and how many of them came from ``nodes``.
    """
    if node_count <= committed_nodes:
        return [], 0
    out: list[tuple[int, dict[str, Any]]] = []
    expected = committed_nodes
    for idx, raw in store.read_slice(root_id, committed_nodes, node_count):
        if idx != expected:
            break
        out.append((idx, raw))
        expected += 1
    finished = len(out)
    if expected < node_count:
        for idx, raw in store.read_pending(root_id):
            if idx < expected:
                continue
            if idx != expected or idx >= node_count:
                break
            out.append((idx, raw))
            expected += 1
    return out, finished


def load_agent_chain(graph: Graph, root_id: str) -> list[Node]:
    if graph._store is None:
        raise LookupError("graph has no backing store")
    summary = graph._summaries.get(root_id)
    committed = summary.committed_nodes if summary is not None else None
    rows = graph._store.read_slice(root_id, 0, committed)
    if summary is not None and summary.node_count > summary.committed_nodes:
        tail, finished = _read_tail(
            graph._store, root_id, summary.committed_nodes, summary.node_count
        )
        rows = [*rows, *tail]
        # Rows read from ``nodes`` are saved for good; count them as committed so
        # a later save neither re-inserts them nor treats them as pending.
        summary.committed_nodes += finished
        summary.node_count = len(rows)
    if not rows:
        raise GraphError(f"agent root {root_id!r} has no persisted nodes")
    annotations = graph._store.read_annotations(
        str(raw["id"]) for _, raw in rows if isinstance(raw.get("id"), str)
    )
    root = graph._roots[root_id]
    chain: list[Node] = []
    seen: set[str] = set()
    for idx, raw in rows:
        parsed = node_from_record(raw, graph=graph)
        if idx == 0:
            if (
                not isinstance(parsed, AgentRoot)
                or parsed.id != root_id
                or parsed.root_id != root_id
            ):
                raise GraphError(f"agent root {parsed.id!r} must name itself as root")
            _sync_root(root, parsed)
            if root_id not in graph._dirty_meta and root_id in annotations:
                root._set_metadata_clean(annotations[root_id])
            node: Node = root
        else:
            _validate_child_node(parsed, root)
            if parsed.id in annotations:
                parsed._set_metadata_clean(annotations[parsed.id])
            node = parsed
        if node.id in seen:
            raise GraphError(f"node {node.id!r} appears twice")
        seen.add(node.id)
        chain.append(node)
        graph._nodes[node.id] = node
        graph._node_roots[node.id] = root_id
    graph._chains[root_id] = chain
    return chain


def load_agent_slice(
    graph: Graph, root_id: str, start: int = 0, stop: int | None = None
) -> list[Node]:
    if graph._store is None:
        raise LookupError("graph has no backing store")
    summary = graph._summaries.get(root_id)
    if summary is not None:
        hi = summary.node_count if stop is None else min(stop, summary.node_count)
        committed_hi = min(hi, summary.committed_nodes)
    else:
        hi = stop
        committed_hi = stop
    rows = graph._store.read_slice(root_id, start, committed_hi)
    if summary is not None and summary.node_count > summary.committed_nodes:
        if hi > summary.committed_nodes:
            tail, _ = _read_tail(
                graph._store, root_id, summary.committed_nodes, summary.node_count
            )
            rows = [*rows, *[(idx, raw) for idx, raw in tail if start <= idx < hi]]
    annotations = graph._store.read_annotations(
        str(raw["id"]) for _, raw in rows if isinstance(raw.get("id"), str)
    )
    root = graph._roots[root_id]
    out: list[Node] = []
    for idx, raw in rows:
        parsed = node_from_record(raw, graph=graph)
        if idx == 0:
            _sync_root(root, parsed)
            if root_id not in graph._dirty_meta and root_id in annotations:
                root._set_metadata_clean(annotations[root_id])
            out.append(root)
        else:
            _validate_child_node(parsed, root)
            if parsed.id in annotations:
                parsed._set_metadata_clean(annotations[parsed.id])
            out.append(parsed)
    return out


# -- save, load, copy ---------------------------------------------------------


def _edge_row(graph: Graph, edge: Edge) -> tuple[str, str, str, str, str, str, int, str]:
    src_root = graph._node_roots.get(edge.source) or (
        graph._nodes[edge.source].root_id if edge.source in graph._nodes else edge.source
    )
    tgt_root = graph._node_roots.get(edge.target) or (
        graph._nodes[edge.target].root_id if edge.target in graph._nodes else edge.target
    )
    return (
        edge.id,
        edge.kind,
        edge.source,
        edge.target,
        src_root,
        tgt_root,
        edge.seq,
        json.dumps(dict(edge.data), ensure_ascii=False, allow_nan=False),
    )


def _done_prefix_len(chain: list[Node]) -> int:
    count = 0
    for node in chain:
        if node.state != DONE:
            break
        count += 1
    return count


def save_graph(
    graph: Graph,
    path: str | Path,
    *,
    rewrite: bool = False,
) -> Path:
    """Atomically commit ``graph`` to ``<path>/graph.db``.

    Normal in-place saves are strictly insert-only for ``nodes`` and ``edges``:
    finished (``DONE``) nodes are inserted into ``nodes``, unfinished tails go
    into ``pending`` (replaced on each save), and dirty metadata goes into
    ``annotations``. If an in-place save would have to overwrite or delete
    saved rows (for example after ``edit``/``remove``), this raises
    ``GraphError`` unless ``rewrite=True`` is passed (safe only when no other
    process, load, or copy is reading this ``graph.db``).
    """
    graph._check_writable()
    run = Path(path).resolve()
    same_store = (
        graph._store is not None
        and graph._store_writable
        and graph._store.path == run
        and graph._store.conn is not None
    )

    commit_lens: dict[str, int] = {
        root_id: _done_prefix_len(chain) for root_id, chain in graph._chains.items()
    }
    rewrite_roots: set[str] = set()

    if same_store:
        removed_roots = [rid for rid in graph._removed_roots if rid not in graph._roots]
        removed_edges = graph._committed_edges - set(graph._edges)
        for root_id, chain in graph._chains.items():
            prev = graph._summaries.get(root_id)
            clen = commit_lens[root_id]
            if root_id in graph._rewound_roots:
                rewrite_roots.add(root_id)
            elif prev is not None and clen < prev.committed_nodes:
                rewrite_roots.add(root_id)
        if (removed_roots or removed_edges or rewrite_roots) and not rewrite:
            raise GraphError(
                "saving in place would rewrite saved history; save to a new path (fork) "
                "or pass rewrite=True when no other reader is open"
            )

    dst = graph._store if same_store else GraphStore(run)
    src = None if same_store else graph._store
    new_summaries: dict[str, AgentSummary] = {}
    all_edges = graph.edges()
    all_edge_ids = {e.id for e in all_edges}

    try:
        with dst.transaction(attach_src=src):
            if not same_store:
                dst.clear_graph_tables()
                if src is not None and src.conn is not None:
                    unloaded = [
                        (
                            rid,
                            graph._summaries[rid].committed_nodes,
                            graph._summaries[rid].node_count,
                        )
                        for rid in graph._roots
                        if rid not in graph._chains and rid in graph._summaries
                    ]
                    for rid, finished in dst.copy_from_attached(unloaded).items():
                        graph._summaries[rid] = graph._summaries[rid].copy()
                        graph._summaries[rid].committed_nodes += finished
            elif rewrite:
                for rid in graph._removed_roots:
                    if rid not in graph._roots:
                        dst.delete_agent(rid)

            for root_id, root in graph._roots.items():
                prev = graph._summaries.get(root_id)
                if root_id not in graph._chains:
                    if prev is None:
                        raise GraphError(f"unloaded agent {root_id!r} has no summary")
                    updated = prev.copy()
                    if not same_store:
                        dst.upsert_agent(
                            root_id, root.seq, updated, node_record(root, include_metadata=False)
                        )
                    new_summaries[root_id] = updated
                    continue

                chain = graph._chains[root_id]
                clen = commit_lens[root_id]
                committed_chain = chain[:clen]
                pending_chain = chain[clen:]
                had_pending = prev is not None and prev.node_count > prev.committed_nodes
                if not same_store or (rewrite and root_id in rewrite_roots):
                    if same_store:
                        dst.delete_agent_nodes(root_id)
                    rows = [
                        (
                            node.id,
                            root_id,
                            idx,
                            node.seq,
                            node_record(node, include_metadata=False),
                        )
                        for idx, node in enumerate(committed_chain)
                    ]
                    dst.insert_nodes(rows)
                    pending_rows = [
                        (
                            node.id,
                            root_id,
                            idx,
                            node.seq,
                            node_record(node, include_metadata=False),
                        )
                        for idx, node in enumerate(pending_chain, start=clen)
                    ]
                    if pending_rows or same_store:
                        dst.replace_pending(root_id, pending_rows)
                    updated = compute_agent_summary(root, chain, committed_nodes=clen)
                    dst.upsert_agent(
                        root_id, root.seq, updated, node_record(root, include_metadata=False)
                    )
                    new_summaries[root_id] = updated
                else:
                    start = prev.committed_nodes if prev is not None else 0
                    appended = committed_chain[start:]
                    rows = [
                        (
                            node.id,
                            root_id,
                            idx,
                            node.seq,
                            node_record(node, include_metadata=False),
                        )
                        for idx, node in enumerate(appended, start=start)
                    ]
                    pending_rows = [
                        (
                            node.id,
                            root_id,
                            idx,
                            node.seq,
                            node_record(node, include_metadata=False),
                        )
                        for idx, node in enumerate(pending_chain, start=clen)
                    ]
                    if rows or pending_rows or had_pending or prev is None:
                        dst.insert_nodes(rows)
                        if pending_rows or had_pending:
                            dst.replace_pending(root_id, pending_rows)
                        updated = compute_agent_summary(root, chain, committed_nodes=clen)
                        dst.upsert_agent(
                            root_id, root.seq, updated, node_record(root, include_metadata=False)
                        )
                    else:
                        updated = prev.copy()
                    new_summaries[root_id] = updated

            if not same_store:
                dst.replace_edges([_edge_row(graph, edge) for edge in all_edges])
            else:
                if rewrite:
                    removed = graph._committed_edges - all_edge_ids
                    if removed:
                        dst.delete_edges(removed)
                added = all_edge_ids - graph._committed_edges
                if added:
                    dst.insert_edges([_edge_row(graph, graph._edges[eid]) for eid in added])

            # Persist metadata into the separate annotations table (latest wins).
            to_upsert: list[tuple[str, dict[str, Any]]] = []
            to_delete: list[str] = []
            if not same_store:
                for root_id, root in graph._roots.items():
                    if root_id not in graph._chains:
                        if root_id in graph._dirty_meta:
                            if root.metadata:
                                to_upsert.append(
                                    (
                                        root_id,
                                        strict_json(root.metadata, f"node {root_id!r} metadata"),
                                    )
                                )
                            else:
                                to_delete.append(root_id)
                        continue
                    for node in graph._chains[root_id]:
                        if node.metadata:
                            to_upsert.append(
                                (node.id, strict_json(node.metadata, f"node {node.id!r} metadata"))
                            )
            else:
                for nid in list(graph._dirty_meta):
                    node = graph._nodes.get(nid)
                    if node is not None and node.metadata:
                        to_upsert.append(
                            (nid, strict_json(node.metadata, f"node {nid!r} metadata"))
                        )
                    else:
                        to_delete.append(nid)
            if to_upsert:
                dst.upsert_annotations(to_upsert)
            if to_delete:
                dst.delete_annotations(to_delete)

            dst.flush_blobs()
            dst.write_meta(
                [
                    ("format", str(FORMAT_VERSION)),
                    ("id", graph.id),
                    ("seq", str(graph._seq)),
                    ("metadata", json.dumps(strict_json(graph.metadata, "graph metadata"))),
                ]
            )
    except Exception:
        if not same_store:
            dst.close()
        raise

    graph._removed_roots.clear()
    graph._rewound_roots.clear()
    graph._dirty_meta.clear()
    if graph._store is not None and graph._store is not dst and graph._store_writable:
        graph._store.close()
    graph._store = dst
    graph._store_writable = True
    graph._summaries = new_summaries
    graph._committed_edges = all_edge_ids
    return run


def load_graph(path: str | Path, *, lazy: bool = True, readonly: bool = False) -> Graph:
    """Read a run directory written by ``save_graph`` (lazy by default; supports legacy Format 7/8)."""
    run = Path(path)
    if (run / "graph.db").exists():
        return _load_sqlite_graph(run, lazy=lazy, readonly=readonly)
    if (run / "graph.json").exists():
        graph = _load_legacy_json_graph(run, run / "graph.json")
        graph._readonly = readonly
        return graph
    raise FileNotFoundError(f"no graph.db or graph.json in {run}")


def _load_sqlite_graph(run: Path, *, lazy: bool, readonly: bool) -> Graph:
    store = GraphStore(run, create=False, readonly=readonly)
    try:
        meta = store.read_meta()
        version = int(meta.get("format", "0"))
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{run} was saved in run format {version or 1}, and this rlmflow reads only "
                f"formats {', '.join(map(str, READS))}; rerun it with this version."
            )
        graph = Graph(_text(meta.get("id"), "graph id"))
        graph.metadata = _dict(json.loads(meta.get("metadata", "{}")), "graph metadata")
        graph._seq = int(meta.get("seq", "0"))
        graph._store = store
        graph._store_writable = not readonly
        graph._readonly = readonly

        for (
            root_id,
            status,
            node_count,
            committed_nodes,
            last_seq,
            last_turn_index,
            error_count,
            usage_s,
            usage_turns,
            cost_turns,
            rec,
        ) in store.read_agents():
            root = node_from_record(rec, graph=graph)
            if not isinstance(root, AgentRoot) or root.id != root_id or root.root_id != root_id:
                raise GraphError(f"agent root {root.id!r} must name itself as root")
            u = json.loads(usage_s)
            graph._roots[root_id] = root
            graph._nodes[root_id] = root
            graph._node_roots[root_id] = root_id
            graph._summaries[root_id] = AgentSummary(
                root_id=root_id,
                status=status,
                node_count=node_count,
                last_seq=last_seq,
                last_turn_index=last_turn_index,
                error_count=error_count,
                usage=LLMUsage(
                    int(u.get("input_tokens", 0)),
                    int(u.get("output_tokens", 0)),
                    int(u.get("reasoning_tokens", 0)),
                    float(u.get("cost_usd", 0.0)),
                ),
                usage_turns=int(usage_turns),
                cost_turns=int(cost_turns),
                committed_nodes=int(committed_nodes),
            )

        root_annotations = store.read_annotations(graph._roots.keys())
        for root_id, meta_dict in root_annotations.items():
            graph._roots[root_id]._set_metadata_clean(meta_dict)

        if (bad := store.find_dangling_edge()) is not None:
            eid, src, tgt = bad
            missing = src if store.locate_node_root(src) is None else tgt
            raise GraphError(f"edge {eid!r} points at missing {missing!r}")

        for eid, kind, src, tgt, src_root, tgt_root, seq, data_s in store.read_edges():
            edge = Edge(kind, src, tgt, json.loads(data_s), eid, seq)
            graph._node_roots[src] = src_root
            graph._node_roots[tgt] = tgt_root
            graph._index(edge, source_root=src_root)
        graph._committed_edges = set(graph._edges)

        if not lazy:
            graph.materialize()
        return graph
    except Exception:
        store.close()
        raise


def _load_legacy_json_graph(run: Path, json_file: Path) -> Graph:
    try:
        document = json.loads(json_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{json_file} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise TypeError(f"{json_file} must contain a JSON object")
    version = document.get("format")
    if version not in (7, 8):
        raise ValueError(
            f"{run} was saved in run format {version or 1}, and this rlmflow reads only "
            f"formats {', '.join(map(str, READS))}; rerun it with this version."
        )
    blob_dir = run / "blobs"

    def resolve_legacy(_path: str, item: Any) -> Any:
        if isinstance(item, dict) and set(item) == {BLOB_REF_KEY, "encoding", "bytes"}:
            digest = item[BLOB_REF_KEY]
            text = (blob_dir / f"{digest}.txt").read_text(encoding="utf-8")
            encoded = text.encode("utf-8")
            if len(encoded) != item["bytes"] or hashlib.sha256(encoded).hexdigest() != digest:
                raise ValueError(f"blob {digest} failed integrity validation")
            return text
        return RECURSE

    for record in _list(document, "nodes"):
        record["input"] = transform_argument(
            _dict(record.get("input"), "node input"), resolve_legacy, path=""
        )
    return from_records(document)


def copy_graph(graph: Graph) -> Graph:
    """Clone ``graph``; unloaded store-backed agents stay unloaded (copy-on-write)."""
    if graph._store is None:
        return from_records(to_records(graph))

    clone = Graph(graph.id)
    clone.metadata = strict_json(graph.metadata, "graph metadata")
    clone._seq = graph._seq
    clone._store = graph._store
    clone._store_writable = False
    clone._removed_roots = set(graph._removed_roots)
    clone._rewound_roots = set(graph._rewound_roots)
    clone._dirty_meta = set(graph._dirty_meta)
    clone._node_roots = dict(graph._node_roots)
    clone._committed_edges = set(graph._committed_edges)

    for root_id, root in graph._roots.items():
        clone._summaries[root_id] = graph._summaries[root_id].copy()
        if root_id not in graph._chains:
            copied_root = node_from_record(node_record(root, include_metadata=True), graph=clone)
            assert isinstance(copied_root, AgentRoot)
            clone._roots[root_id] = copied_root
            clone._nodes[root_id] = copied_root
        else:
            chain: list[Node] = []
            for node in graph._chains[root_id]:
                copied = node_from_record(node_record(node, include_metadata=True), graph=clone)
                chain.append(copied)
                clone._nodes[copied.id] = copied
            assert isinstance(chain[0], AgentRoot)
            clone._roots[root_id] = chain[0]
            clone._chains[root_id] = chain

    for edge in graph.edges():
        clone._index(
            Edge(
                edge.kind,
                edge.source,
                edge.target,
                strict_json(edge.data, "edge data"),
                edge.id,
                edge.seq,
            ),
            source_root=clone._node_roots.get(edge.source),
        )
    return clone


def _list(document: dict[str, Any], key: str) -> list[dict[str, Any]]:
    items = document.get(key)
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"graph field {key!r} must be a list of objects")
    return items


def _dict(value: Any, what: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{what} must be an object")
    return dict(value)


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string")
    return value


def isoformat(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, UTC).isoformat()


def _epoch(stamp: str | None) -> float | None:
    return datetime.fromisoformat(stamp).timestamp() if stamp else None


__all__ = [
    "BLOB_REF_KEY",
    "BLOB_THRESHOLD_BYTES",
    "FORMAT_VERSION",
    "READS",
    "AgentSummary",
    "GraphStore",
    "compute_agent_summary",
    "copy_graph",
    "edge_record",
    "from_records",
    "load_agent_chain",
    "load_agent_slice",
    "load_graph",
    "node_from_record",
    "node_record",
    "save_graph",
    "to_records",
]
