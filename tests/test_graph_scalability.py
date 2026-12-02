import json

import pytest
from helpers import agent_graph, ran

import rlmflow
from rlmflow import Graph, Node
from rlmflow.graph import LLMUsage, calls, persistence


def chain(length: int) -> tuple[Graph, Node, list[Node]]:
    g, root = agent_graph("deep")
    nodes = [g.append(root, ran(str(index))) for index in range(length)]
    return g, root, nodes


def test_deep_graph_operations_are_iterative(tmp_path):
    g, root, nodes = chain(10_000)

    assert root.nodes() == [root, *nodes]
    assert nodes[-1].transcript() == [root, *nodes]

    g.save(tmp_path / "deep")
    loaded = Graph.load(tmp_path / "deep")
    assert len(loaded.agent_root(root.id).nodes()) == 10_001
    assert len(loaded) == len(g)

    branch = g.fork(nodes[4_999])
    assert [n.id for n in branch.agent_root(root.id).nodes()] == [
        n.id for n in [root, *nodes[:5_000]]
    ]
    assert len(root.nodes()) == 10_001


def test_deep_agent_chains_are_iterative():
    g, root = agent_graph("deep")
    agent = root
    for _ in range(2_000):
        agent = g.start("deeper", parent=agent)

    assert (len(agent.lineage()) - 1) == 2_000
    assert len(root.subtree()) == 2_001
    assert agent.lineage()[0] is root


def test_persistence_preserves_the_task_node_without_sharing_values(tmp_path):
    g = Graph()
    root = g.start("configured", agent="fast", name="lead", doc={"value": [1]})

    branch = g.fork(root)
    g.save(tmp_path / "configured")
    loaded = Graph.load(tmp_path / "configured").agent_root(root.id)

    for copy in (branch.agent_root(root.id), loaded):
        assert (copy.agent, copy.name, copy.task) == ("fast", "lead", "configured")
    assert loaded.input == root.input and loaded.input is not root.input
    assert loaded.input["doc"] is not root.input["doc"]


def test_reads_count_usage_agents_and_errors():
    g, root = agent_graph("indexed")
    g.append(
        root, Node("assistant", "answer", data={"usage": {"input_tokens": 7, "output_tokens": 3}})
    )
    code_node = g.append(root, ran("delegate"))
    child = g.start("child", parent=code_node, name="child")
    error = g.append(child, ran("1/0", "ZeroDivisionError", error=True))

    assert g.usage() == LLMUsage(input_tokens=7, output_tokens=3)
    assert g.usage([child]) == LLMUsage()
    assert root.subtree() == [root, child]
    assert g.agent_root(child.id) is child
    assert [n for n in g.nodes() if n.error] == [error]
    assert len(g.nodes()) == 5 and len(g.agent_roots()) == 2


def test_saved_graph_is_flat_ordered_and_strict(tmp_path):
    import sqlite3

    g, root, _nodes = chain(4)
    run = g.save(tmp_path / "run")
    with sqlite3.connect(run / "graph.db") as conn:
        items = [
            json.loads(r)
            for (r,) in conn.execute(
                "SELECT record FROM nodes WHERE root_id = ? ORDER BY idx", (root.id,)
            ).fetchall()
        ]
    seqs = [item["seq"] for item in items]
    assert seqs == sorted(seqs)
    assert all("children" not in item and "parent_id" not in item for item in items)

    def broken(edit) -> Graph:
        data = json.loads(json.dumps(items[1]))
        edit(data)
        with sqlite3.connect(run / "graph.db") as conn:
            conn.execute("UPDATE nodes SET record = ? WHERE id = ?", (json.dumps(data), data["id"]))
        return Graph.load(run, lazy=False)

    with pytest.raises(ValueError, match="unknown state 'pending'"):
        broken(lambda row: row.update(state="pending"))
    with pytest.raises(ValueError, match="role must be 'user' or 'assistant'"):
        broken(lambda row: row.update(role="tool"))
    with pytest.raises(TypeError, match="data must be an object"):
        broken(lambda row: row.update(data=[]))


def test_persistence_validates_and_round_trips_recorded_calls(tmp_path):
    g, root = agent_graph("root")
    code_node = ran("query", "done")
    calls.record(code_node, "llm_query", "q", value={"answer": 42})
    g.append(root, code_node)

    g.save(tmp_path / "run")
    loaded_code = Graph.load(tmp_path / "run").node(code_node.id)
    assert calls.CallLog(loaded_code).claim("llm_query", "q")["value"] == {"answer": 42}

    code_node.calls.append({"tool": "llm_query", "value": object()})
    with pytest.raises(TypeError, match="must be strict JSON"):
        g.save(tmp_path / "bad")


def test_graph_file_is_the_atomic_save_commit_point(tmp_path, monkeypatch):
    g, root, _nodes = chain(2)
    run = g.save(tmp_path / "run")
    committed = [node.id for node in g.nodes()]
    g.append(root, ran("new work"))

    def interrupt_commit(self):
        raise OSError("simulated crash before db commit")

    monkeypatch.setattr(persistence.GraphStore, "flush_blobs", interrupt_commit)
    with pytest.raises(OSError, match="simulated crash"):
        g.save(run)

    assert [node.id for node in Graph.load(run).nodes()] == committed


def test_large_inputs_are_content_addressed_once(tmp_path):
    import sqlite3

    large = "payment,row\n" + ("merchant,100.00\n" * 8_000)
    g, root = agent_graph("root", args={"data": large})
    code_node = g.append(root, ran("delegate"))
    child = g.start("child", parent=code_node, name="child", data=large)

    run = g.save(tmp_path / "run")
    with sqlite3.connect(run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1
        root_rec = json.loads(
            conn.execute("SELECT record FROM nodes WHERE id = ?", (root.id,)).fetchone()[0]
        )
        child_rec = json.loads(
            conn.execute("SELECT record FROM nodes WHERE id = ?", (child.id,)).fetchone()[0]
        )
        refs = [root_rec["input"]["data"], child_rec["input"]["data"]]
        assert len(refs) == 2 and len({json.dumps(ref, sort_keys=True) for ref in refs}) == 1
        assert large not in json.dumps(root_rec)

    loaded = Graph.load(run)
    assert loaded.agent_root(root.id).input["data"] == large
    assert loaded.agent_root(child.id).input["data"] == large


def test_lazy_load_reads_manifest_only_and_supports_slices_and_eviction(tmp_path):
    g, root, nodes = chain(200)
    sibling = g.start("sibling", name="sibling")
    for i in range(50):
        g.append(sibling, ran(f"sib_{i}", f"out_{i}"))
    g.append(
        root,
        Node(
            "assistant",
            "done",
            data={"usage": {"input_tokens": 11, "output_tokens": 5}, "seen": 201, "terminal": True},
            result="ok",
        ),
    )
    run = g.save(tmp_path / "run")

    loaded = Graph.load(run)
    l_root = loaded.agent_root(root.id)
    l_sib = loaded.agent_root(sibling.id)

    # Nothing materialized on lazy load
    assert not loaded.is_loaded(l_root)
    assert not loaded.is_loaded(l_sib)
    assert len(loaded) == len(g)
    assert l_root.node_count == 202
    assert l_sib.node_count == 51
    assert l_root.status() == "done"
    assert l_sib.status() == "running"
    assert loaded.usage() == LLMUsage(input_tokens=11, output_tokens=5)
    assert l_root.final_result() == "ok"
    assert not loaded.is_loaded(l_root)

    # Slice and tail read via offsets.bin without loading the whole chain
    window = l_root.slice(100, 105)
    assert [n.id for n in window] == [n.id for n in nodes[99:104]]
    assert not loaded.is_loaded(l_root)

    tail = l_sib.tail(3)
    assert [n.output for n in tail] == ["out_47", "out_48", "out_49"]
    assert not loaded.is_loaded(l_sib)

    streamed = list(l_sib.iter_nodes(batch=10))
    assert len(streamed) == 51
    assert not loaded.is_loaded(l_sib)

    # Materializing one agent leaves the sibling unloaded
    assert len(l_root.nodes()) == 202
    assert loaded.is_loaded(l_root)
    assert not loaded.is_loaded(l_sib)

    # Evicting a clean agent drops it back out of RAM
    assert loaded.evict(l_root) is True
    assert not loaded.is_loaded(l_root)
    assert l_root.node_count == 202

    # Dirty (unsaved) agents cannot be evicted
    loaded.append(l_root, ran("unsaved"))
    assert loaded.evict(l_root) is False


def test_large_strings_are_deduplicated_transparently_in_store(tmp_path):
    import sqlite3

    big = "HEADER: important summary\n" + ("payload-line\n" * 10_000)
    g, root = agent_graph("root", args={"doc": big})
    node = g.append(root, Node("assistant", "step", code="x = 1", output=big))
    run = g.save(tmp_path / "run")

    # Stored once in blobs, not duplicated in node JSON
    with sqlite3.connect(run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1

    # Transparently restored as normal strings on read (and shared in RAM)
    loaded = Graph.load(run)
    assert loaded.agent_root(root.id).input["doc"] == big
    assert loaded.node(node.id).output == big
    assert loaded.agent_root(root.id).input["doc"] is loaded.node(node.id).output

    # lazy=False materializes all agent chains upfront
    eager = Graph.load(run, lazy=False)
    assert eager.is_loaded(root.id)
    assert eager.node(node.id).output == big


def test_incremental_save_only_appends_dirty_agents(tmp_path, monkeypatch):
    g, root = agent_graph("root")
    sib = g.start("sibling", name="sibling")
    g.append(root, ran("a"))
    g.append(sib, ran("b"))
    run = g.save(tmp_path / "run")

    # Track which node ids get serialized during an incremental save
    serialized: list[str] = []
    real_node_record = persistence.node_record

    def spy_node_record(node, **kwargs):
        serialized.append(node.id)
        return real_node_record(node, **kwargs)

    monkeypatch.setattr(persistence, "node_record", spy_node_record)
    new_node = g.append(root, ran("c"))
    g.save(run)

    # Only the new node (plus root's agent summary header) was serialized; earlier nodes were skipped
    assert new_node.id in serialized
    assert sib.nodes()[1].id not in serialized
    assert root.nodes()[1].id not in serialized

    reloaded = Graph.load(run)
    assert reloaded.agent_root(root.id).node_count == 3
    assert reloaded.agent_root(sib.id).node_count == 2


def test_cow_fork_keeps_untouched_agents_unloaded(tmp_path):
    g, root = agent_graph("root")
    step1 = g.append(root, ran("step1"))
    g.append(root, ran("step2"))
    sib = g.start("sibling", name="sibling")
    for i in range(20):
        g.append(sib, ran(f"s{i}"))
    run = g.save(tmp_path / "run")

    loaded = Graph.load(run)
    assert not loaded.is_loaded(root.id)
    assert not loaded.is_loaded(sib.id)

    branch = loaded.fork(loaded.node(step1.id))
    # Fork materialized root (cut point) but kept untouched sibling unloaded
    assert branch.is_loaded(root.id)
    assert not branch.is_loaded(sib.id)
    assert branch.agent_root(root.id).node_count == 2
    assert branch.agent_root(sib.id).node_count == 21

    # Saving the fork to a new directory copies the unloaded sibling without loading it
    branch_dir = branch.save(tmp_path / "branch")
    assert not branch.is_loaded(sib.id)
    reloaded = Graph.load(branch_dir)
    assert reloaded.agent_root(root.id).node_count == 2
    assert reloaded.agent_root(sib.id).node_count == 21


def test_load_supports_legacy_format_8_monolithic_graph(tmp_path):
    g, root = agent_graph("legacy", args={"doc": "y" * 70_000})
    g.append(root, ran("x = 1", "ok"))
    doc = persistence.to_records(g)
    doc["format"] = 8
    run = tmp_path / "v8"
    run.mkdir()
    (run / "graph.json").write_text(json.dumps(doc))

    loaded = Graph.load(run)
    assert loaded.agent_root(root.id).input["doc"] == "y" * 70_000
    assert len(loaded.agent_root(root.id).nodes()) == 2


def test_large_metadata_is_deduplicated_and_incremental_metadata_updates_persist(tmp_path):
    import sqlite3

    from rlmflow.repl import record_metadata

    g, root = agent_graph("meta")
    step = g.append(root, ran("x = 1", "ok"))
    big_trace = "frame-" + ("z" * 80_000)
    record_metadata("trace", big_trace, node=step)
    run = g.save(tmp_path / "run")

    with sqlite3.connect(run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1

    loaded = Graph.load(run)
    assert loaded.node(step.id).metadata == {"trace": big_trace}

    # Updating metadata on an already-saved DONE node persists on incremental save
    record_metadata("score", 0.99, node=step)
    g.save(run)
    reloaded = Graph.load(run)
    assert reloaded.node(step.id).metadata["score"] == 0.99


def test_write_once_save_fork_to_edit_and_explicit_rewrite(tmp_path):
    """Rules 1 & 3: default save is insert-only; fork to edit, or pass rewrite=True."""
    import sqlite3

    from rlmflow.graph.graph import GraphError

    g, root_a = agent_graph("task a")
    g.append(root_a, ran("a-0", "out-a0"))
    root_b = g.start("task b", name="b")
    b0 = g.append(root_b, Node("assistant", "b-0"))
    g.append(root_b, Node("assistant", "b-1"))
    g.append(root_b, Node("assistant", "b-2"))
    run = g.save(tmp_path / "run")
    g.close()

    parent = Graph.load(run)
    clone = parent.copy()
    assert not clone.is_loaded(root_a.id)
    assert not clone.is_loaded(root_b.id)

    # 1. Parent appends to root_a and saves in place (insert-only, allowed!)
    extra = parent.append(parent.agent_root(root_a.id), ran("a-1", "out-a1"))
    parent.save(run)

    # Clone stays pinned to its original prefix (idx < committed_nodes)
    assert extra.id not in clone
    assert len(clone.agent_root(root_a.id).slice(0, 10)) == 2
    assert len(clone.agent_root(root_a.id).nodes()) == 2

    # 2. Parent edits b-0 -> default save() MUST raise
    parent.edit(parent.node(b0.id), text="PARENT-EDIT")
    with pytest.raises(GraphError, match="rewrite=True"):
        parent.save(run)

    # 3. Fork, edit branch, save branch to a new path -> parent's graph.db is untouched
    branch = clone.fork(clone.node(b0.id))
    branch.edit(branch.node(b0.id), text="BRANCH-EDIT")
    with sqlite3.connect(run / "graph.db") as conn:
        before_rows = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    branch_dir = branch.save(tmp_path / "branch")
    with sqlite3.connect(run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == before_rows
    assert [n.text for n in Graph.load(branch_dir).agent_root(root_b.id).nodes()] == [
        "task b",
        "BRANCH-EDIT",
    ]
    assert [n.text for n in Graph.load(run).agent_root(root_b.id).nodes()] == [
        "task b",
        "b-0",
        "b-1",
        "b-2",
    ]

    # 4. Explicit rewrite=True succeeds when editing a single run in place
    clone.close()
    parent.save(run, rewrite=True)
    assert [n.text for n in Graph.load(run).agent_root(root_b.id).nodes()] == [
        "task b",
        "PARENT-EDIT",
    ]
    parent.close()


def test_annotations_table_tags_without_touching_node_rows(tmp_path):
    """Rule 2: tagging a finished evicted run or saved node writes only to annotations."""
    import sqlite3

    from rlmflow.repl import record_metadata

    g = Graph()
    run_root = g.start("research attempt", agent="default", name="attempt")
    steps = [g.append(run_root, Node("assistant", f"step {i}")) for i in range(50)]
    path = g.save(tmp_path / "pop")
    assert g.evict(run_root) is True

    with sqlite3.connect(path / "graph.db") as conn:
        initial_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    assert initial_nodes == 51

    # Tag the finished, evicted run 5 times -> zero new node rows, 1 annotations row
    for i in range(5):
        run_root.metadata["score"] = i / 10
        g.save(path)

    with sqlite3.connect(path / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == initial_nodes
        assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1

    reloaded = Graph.load(path)
    assert reloaded.agent_root(run_root.id).metadata == {"score": 0.4}
    assert reloaded.agent_root(run_root.id).nodes()[0].metadata == {"score": 0.4}

    # Direct node.metadata[...] = and record_metadata(..., append=True) on saved non-root node
    target = reloaded.node(steps[3].id)
    target.metadata["direct"] = "kept"
    record_metadata("notes", "a", append=True, node=target)
    record_metadata("notes", "b", append=True, node=target)
    reloaded.save(path)

    with sqlite3.connect(path / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == initial_nodes
        assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 2

    reloaded2 = Graph.load(path)
    assert reloaded2.node(steps[3].id).metadata == {"direct": "kept", "notes": ["a", "b"]}
    g.close()
    reloaded.close()
    reloaded2.close()


def test_checkpoint_evicts_finished_runs_automatically(tmp_path):
    from rlmflow import Checkpoint
    from rlmflow.graph.nodes import final_node

    g, root = agent_graph("active")
    child = g.start("done-child", name="child")
    g.append(child, final_node("child-ok", 1))
    step = g.append(root, ran("work", "still running"))

    ckpt = Checkpoint(tmp_path / "ckpt", interval_nodes=1)
    ckpt(step)

    # Finished child was evicted after flush; active root stayed loaded
    assert not g.is_loaded(child.id)
    assert g.is_loaded(root.id)
    assert child.status() == "done"
    assert child.final_result() == "child-ok"
    assert step.transcript() == [root, step]


def test_incremental_save_diffs_edges_instead_of_rewriting_all(tmp_path, monkeypatch):
    g, root = agent_graph("edges")
    n1 = g.append(root, ran("1"))
    n2 = g.append(root, ran("2"))
    e1 = g.link("note", root, n1)
    run = g.save(tmp_path / "run")

    store = g._store
    assert store is not None
    calls_seen: dict[str, list] = {"replace": [], "insert": [], "delete": []}
    real_insert = store.insert_edges
    real_delete = store.delete_edges

    def spy_replace(rows):
        calls_seen["replace"].append(rows)

    def spy_insert(rows):
        calls_seen["insert"].append(rows)
        return real_insert(rows)

    def spy_delete(ids):
        ids_list = list(ids)
        calls_seen["delete"].append(ids_list)
        return real_delete(ids_list)

    monkeypatch.setattr(store, "replace_edges", spy_replace)
    monkeypatch.setattr(store, "insert_edges", spy_insert)
    monkeypatch.setattr(store, "delete_edges", spy_delete)

    g.unlink(e1)
    e2 = g.link("note", n1, n2)
    g.save(run, rewrite=True)

    assert calls_seen["replace"] == []
    assert calls_seen["delete"] == [[e1.id]]
    assert len(calls_seen["insert"]) == 1 and calls_seen["insert"][0][0][0] == e2.id

    reloaded = Graph.load(run)
    assert [e.id for e in reloaded.edges()] == [e2.id]


def test_removed_apis_have_no_compatibility_aliases():
    for name in ("to_dict", "tokens", "walk", "fork", "append", "parent_agent", "next", "prev"):
        assert not hasattr(Node, name), name
    for name in ("frontier", "sub_agents", "save", "load", "type", "agent_id", "root_data"):
        assert not hasattr(Node, name), name
    for name in ("attach", "merge", "as_of", "items", "depends_on", "inputs", "tree", "terminal"):
        assert not hasattr(Graph, name), name
    for name in (
        "add_agent",
        "add_edge",
        "remove_edge",
        "link_return",
        "deliver",
        "busy",
        "subscribe",
        "history",
        "tail",
        "status",
        "result",
        "children",
        "parent",
        "lineage",
        "subtree",
        "path",
        "last_turn",
        "owner",
    ):
        assert not hasattr(Graph, name), name
    for name in ("RootData", "CODE", "LLM", "MESSAGE", "IDLE", "PooledLLMClient"):
        assert not hasattr(rlmflow, name), name
    assert not hasattr(persistence, "to_document")


def test_separate_loads_and_processes_stay_isolated_on_appends_and_readonly(tmp_path):
    """Cross-load, cross-process append isolation, and readonly=True enforcement."""
    import subprocess
    import sys

    from rlmflow.graph.graph import GraphError

    run = tmp_path / "pop"
    g = Graph()
    b = g.start("task b", agent="default", name="b")
    for i in range(3):
        g.append(b, Node("assistant", f"b-{i}"))
    g.save(run)
    g.close()

    # 1. Same process: writer appends and saves; reader keeps its original prefix
    writer = Graph.load(run)
    reader = Graph.load(run, readonly=True)
    writer.append(writer.agent_root(b.id), Node("assistant", "b-3"))
    writer.save(run)
    assert [n.text for n in reader.agent_root(b.id).nodes()] == ["task b", "b-0", "b-1", "b-2"]
    assert [n.text for n in Graph.load(run).agent_root(b.id).nodes()] == [
        "task b",
        "b-0",
        "b-1",
        "b-2",
        "b-3",
    ]

    # 2. Cross-process: another process appends and saves; reader keeps its original prefix
    reader2 = Graph.load(run, readonly=True)
    child_code = (
        "from rlmflow import Graph\n"
        "from rlmflow.graph.nodes import Node\n"
        f"g = Graph.load({str(run)!r})\n"
        f"g.append(g.agent_root({b.id!r}), Node('assistant', 'b-4'))\n"
        f"g.save({str(run)!r})\n"
        "g.close()\n"
    )
    subprocess.run([sys.executable, "-c", child_code], check=True)
    assert [n.text for n in reader2.agent_root(b.id).nodes()] == [
        "task b",
        "b-0",
        "b-1",
        "b-2",
        "b-3",
    ]
    assert [n.text for n in Graph.load(run).agent_root(b.id).nodes()] == [
        "task b",
        "b-0",
        "b-1",
        "b-2",
        "b-3",
        "b-4",
    ]

    # 3. readonly=True rejects all mutations and saves
    ro_root = reader2.agent_root(b.id)
    with pytest.raises(GraphError, match="read-only"):
        reader2.save(tmp_path / "other")
    with pytest.raises(GraphError, match="read-only"):
        reader2.edit(ro_root.nodes()[1], text="nope")
    with pytest.raises(GraphError, match="read-only"):
        reader2.delete(ro_root.nodes()[1])
    with pytest.raises(GraphError, match="read-only"):
        reader2.remove(ro_root)
    with pytest.raises(GraphError, match="read-only"):
        reader2.start("nope")
    with pytest.raises(GraphError, match="read-only"):
        ro_root.metadata["x"] = 1

    # Copying a readonly graph produces a writable fork
    writable_copy = reader2.copy()
    writable_copy.append(writable_copy.agent_root(b.id), Node("assistant", "forked"))
    writable_copy.save(tmp_path / "forked")

    for obj in (writer, reader, reader2, writable_copy):
        obj.close()


def test_flow_with_checkpoint_never_updates_or_deletes_node_or_edge_rows(tmp_path):
    """Rule 1 check: a full scripted Flow run (with child launch) is strictly insert-only."""
    import asyncio

    from helpers import ScriptedFlow, StubLLM, first_user
    from helpers import reasoning_repl as block

    from rlmflow.budget import Checkpoint

    def respond(messages):
        q = first_user(messages)
        if q == "parent":
            if len(messages) <= 2:
                return block("child = launch_agent('sub')\nres = await child\nsubmit('p:' + res)")
            return block("submit('p:done')")
        return block("submit('sub-ok')")

    g = Graph()
    root = g.start("parent", agent="default")
    flow = ScriptedFlow(StubLLM(respond))
    ckpt = Checkpoint(tmp_path / "live_pop", interval_nodes=1, evict_done=True)

    sql_log: list[str] = []

    async def run():
        try:
            async for _ in flow.stream(g, hooks=[ckpt]):
                if g._store is not None and not sql_log:
                    g._store.conn.set_trace_callback(sql_log.append)
        finally:
            await flow.aclose()

    asyncio.run(run())
    assert root.final_result() == "p:sub-ok"

    bad = [
        stmt
        for stmt in sql_log
        if any(
            stmt.lstrip().upper().startswith(prefix)
            for prefix in (
                "UPDATE NODES",
                "DELETE FROM NODES",
                "INSERT OR REPLACE INTO NODES",
                "UPDATE EDGES",
                "DELETE FROM EDGES",
                "INSERT OR REPLACE INTO EDGES",
            )
        )
    ]
    assert bad == [], f"unexpected in-place node/edge mutations during Flow: {bad}"

    reloaded = Graph.load(tmp_path / "live_pop")
    assert reloaded.agent_root(root.id).final_result() == "p:sub-ok"
    assert len(reloaded.agent_root(root.id).children()) == 1

    # Also trace fork -> edit -> save -> resume with Checkpoint
    first_step = [n for n in reloaded.agent_root(root.id).nodes() if n.role == "assistant"][0]
    branch = reloaded.fork(first_step)
    branch.edit(branch.node(first_step.id), code="submit('forked-ok')")
    branch_dir = branch.save(tmp_path / "fork_pop")
    fork_sql: list[str] = []
    assert branch._store is not None
    branch._store.conn.set_trace_callback(fork_sql.append)
    fork_flow = ScriptedFlow(StubLLM(respond))
    fork_ckpt = Checkpoint(branch_dir, interval_nodes=1, evict_done=True)

    async def run_fork():
        try:
            await fork_flow.resume(branch, hooks=[fork_ckpt])
        finally:
            await fork_flow.aclose()

    asyncio.run(run_fork())
    bad_fork = [
        stmt
        for stmt in fork_sql
        if any(
            stmt.lstrip().upper().startswith(prefix)
            for prefix in (
                "UPDATE NODES",
                "DELETE FROM NODES",
                "INSERT OR REPLACE INTO NODES",
                "UPDATE EDGES",
                "DELETE FROM EDGES",
                "INSERT OR REPLACE INTO EDGES",
            )
        )
    ]
    assert bad_fork == [], f"unexpected in-place node/edge mutations during fork resume: {bad_fork}"
    assert branch.agent_root(root.id).final_result() == "forked-ok"
    assert Graph.load(branch_dir).agent_root(root.id).final_result() == "forked-ok"
    branch.close()
    g.close()
    reloaded.close()


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_fork_edit_save_resume_commits_finished_node_from_pending(tmp_path, use_checkpoint):
    """Regression test for rlmflow-store-handoff.md §2 & §4 (pending table)."""
    import asyncio
    import sqlite3

    from helpers import ScriptedFlow, StubLLM
    from helpers import reasoning_repl as block

    from rlmflow.budget import Checkpoint

    flow = ScriptedFlow(StubLLM(lambda _m: block("x = 1\nsubmit('first')")))
    g = Graph()
    root = g.start("task", agent="default")

    async def run():
        try:
            async for _ in flow.stream(g):
                pass
            step = [n for n in root.nodes() if n.role == "assistant"][0]
            branch = g.fork(step)
            branch.edit(branch.node(step.id), code="submit('edited')")
            bp = branch.save(tmp_path / f"branch_{use_checkpoint}")

            # Before resume: edited READY node lives in pending, NOT in nodes
            with sqlite3.connect(bp / "graph.db") as conn:
                assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 1
                assert conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0] == 1

            hooks = [Checkpoint(bp, interval_nodes=1, evict_done=True)] if use_checkpoint else []
            await flow.resume(branch, hooks=hooks)
            if not use_checkpoint:
                branch.save(bp)

            assert branch.agent_root(root.id).final_result() == "edited"
            reloaded = Graph.load(bp)
            assert reloaded.agent_root(root.id).final_result() == "edited"
            with sqlite3.connect(bp / "graph.db") as conn:
                states = [
                    s
                    for (s,) in conn.execute(
                        "SELECT json_extract(record, '$.state') FROM nodes WHERE root_id = ? "
                        "ORDER BY idx",
                        (root.id,),
                    ).fetchall()
                ]
                pending_count = conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0]
            assert states == ["done", "done"]
            assert pending_count == 0
            reloaded.close()
            branch.close()
        finally:
            await flow.aclose()

    asyncio.run(run())


def test_pending_table_fresh_resave_evict_cross_process_and_reader_isolation(tmp_path):
    """Regression tests for rlmflow-store-handoff.md §4 (items 3-6)."""
    import sqlite3
    import subprocess
    import sys

    from rlmflow.graph.nodes import DONE, READY

    # 1. Fresh graph with READY node: save twice without error; READY stays in pending
    g = Graph()
    root = g.start("task", agent="default")
    ready_node = g.append(root, Node("assistant", code="submit('cross-proc')", state=READY))
    run = g.save(tmp_path / "pending_run")
    g.save(run)  # must not raise

    with sqlite3.connect(run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0] == 1

    # 2. evict() on a run with an unfinished tail returns False
    assert g.evict(root) is False

    # 3. Reader loads while writer has a pending tail; writer finishes it and appends more
    reader = Graph.load(run, readonly=True)
    ready_node.state = DONE
    ready_node.output = "ran"
    g.append(root, Node("assistant", "more", state=DONE))
    g.save(run)

    # Reader lazily loads: it keeps the tail it saw at load (now finished, read from
    # ``nodes``), does not see the node appended later, and has no gap or duplicate.
    reader_nodes = reader.agent_root(root.id).nodes()
    assert [n.id for n in reader_nodes] == [root.id, ready_node.id]
    assert reader_nodes[1].state == DONE and reader_nodes[1].output == "ran"
    assert reader.agent_root(root.id).node_count == 2
    reader.close()
    g.close()

    # 4. Saved branch with READY node, loaded and resumed in a SEPARATE process
    g2 = Graph()
    r2 = g2.start("task", agent="default")
    g2.append(r2, Node("assistant", code="submit('from-subprocess')", state=READY))
    sub_run = g2.save(tmp_path / "sub_run")
    g2.close()

    child_code = (
        "import asyncio\n"
        "from rlmflow import Agent, Flow, Graph\n"
        "from rlmflow.budget import Checkpoint\n"
        "class DummyLLM:\n"
        "    def chat(self, messages): raise AssertionError('should not call llm')\n"
        "async def main():\n"
        f"    g = Graph.load({str(sub_run)!r})\n"
        "    flow = Flow(agents={'default': Agent()}, llm_clients={'default': DummyLLM()})\n"
        "    try:\n"
        f"        await flow.resume(g, hooks=[Checkpoint({str(sub_run)!r}, interval_nodes=1)])\n"
        "    finally:\n"
        "        await flow.aclose()\n"
        "    g.close()\n"
        "asyncio.run(main())\n"
    )
    subprocess.run([sys.executable, "-c", child_code], check=True)
    done_graph = Graph.load(sub_run)
    assert done_graph.agent_root(r2.id).final_result() == "from-subprocess"
    with sqlite3.connect(sub_run / "graph.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM pending").fetchone()[0] == 0
    done_graph.close()


def test_budget_nearly_spent_does_not_load_unloaded_chains(tmp_path):
    """Regression test for population-graph.md §4.5.3."""
    from helpers import ScriptedFlow, StubLLM

    from rlmflow.budget import Budget
    from rlmflow.graph.nodes import DONE

    g = Graph()
    r1 = g.start("task 1", agent="default")
    g.append(
        r1,
        Node(
            "assistant",
            "step",
            state=DONE,
            data={"usage": {"input_tokens": 300, "output_tokens": 100}, "cost_usd": 0.25},
        ),
    )
    r2 = g.start("task 2", agent="default")
    g.append(
        r2,
        Node(
            "assistant",
            "step",
            state=DONE,
            data={"usage": {"input_tokens": 300, "output_tokens": 100}, "cost_usd": 0.25},
        ),
    )
    run = g.save(tmp_path / "pop")
    g.close()

    loaded = Graph.load(run)
    assert not loaded.is_loaded(r1.id)
    assert not loaded.is_loaded(r2.id)

    flow = ScriptedFlow(StubLLM(lambda _m: ""))
    # 800 tokens across 2 turns -> avg 400/turn -> 800 + 400 >= 1000 => nearly_spent True
    assert Budget(tokens=1000).nearly_spent(flow, loaded) is True
    assert Budget(tokens=5000).nearly_spent(flow, loaded) is False
    # 0.50 usd across 2 turns -> avg 0.25/turn -> 0.50 + 0.25 >= 0.70 => nearly_spent True
    assert Budget(usd=0.70).nearly_spent(flow, loaded) is True
    assert Budget(usd=5.00).nearly_spent(flow, loaded) is False
    # Scoped to r1 alone: 400 tokens in 1 turn -> 400 + 400 >= 700, < 1000
    assert Budget(tokens=700, root=r1.id).nearly_spent(flow, loaded) is True
    assert Budget(tokens=1000, root=r1.id).nearly_spent(flow, loaded) is False

    # Zero chains were loaded!
    assert not loaded.is_loaded(r1.id)
    assert not loaded.is_loaded(r2.id)
    loaded.close()


def test_subtree_scoped_budgets_stop_only_their_own_subtree():
    """Regression test for population-graph.md §4.5.1."""
    import asyncio
    from types import SimpleNamespace

    from helpers import ScriptedFlow, StubLLM, first_user
    from helpers import reasoning_repl as block

    from rlmflow.budget import Budget

    counts = {"a": 0, "b": 0}

    def respond(messages):
        q = first_user(messages)
        counts[q] += 1
        if q == "a":
            # "a" keeps looping until stopped by its subtree budget
            return block("x = 1")
        if counts["b"] >= 3:
            return block("submit('b-done')")
        return block("y = 1")

    g = Graph()
    ra = g.start("a", agent="default")
    rb = g.start("b", agent="default")
    llm = StubLLM(respond)
    llm.last_usage = SimpleNamespace(input_tokens=60, output_tokens=40)
    flow = ScriptedFlow(llm)

    async def run():
        try:
            async for _ in flow.stream(
                g,
                hooks=[
                    Budget(tokens=150, root=ra),
                    Budget(tokens=10_000, root=rb),
                ],
            ):
                pass
        finally:
            await flow.aclose()

    asyncio.run(run())
    assert ra.status() == "done"
    assert ra.final_result() == {"stopped": "budget spent"}
    assert rb.status() == "done"
    assert rb.final_result() == "b-done"


def test_checkpoint_closes_done_repls_and_late_agent_registration_works(tmp_path):
    """Regression test for population-graph.md §4.5.2 and §9 (late registration)."""
    import asyncio

    from helpers import ScriptedFlow, StubLLM, first_user
    from helpers import reasoning_repl as block

    from rlmflow import Agent
    from rlmflow.budget import Checkpoint

    def respond(messages):
        q = first_user(messages)
        return block(f"v = {q!r}\nsubmit('ok:' + v)")

    flow = ScriptedFlow(StubLLM(respond))
    # Register a new versioned agent AFTER Flow was created
    flow.agents["v002"] = Agent()

    g = Graph()
    r1 = g.start("one", agent="default")
    r2 = g.start("two", agent="v002")
    ckpt = Checkpoint(tmp_path / "pop", evict_done=True, close_done_repls=True)

    async def run():
        try:
            async for _ in flow.stream(g, hooks=[ckpt]):
                pass
            # After completion, Checkpoint evicted done chains AND closed their REPLs
            assert not g.is_loaded(r1)
            assert not g.is_loaded(r2)
            assert list(flow.runtime.repls) == []
            assert r1.final_result() == "ok:one"
            assert r2.final_result() == "ok:two"
        finally:
            await flow.aclose()

    asyncio.run(run())
    g.close()


@pytest.mark.parametrize("load_chain_first", [True, False])
def test_reader_keeps_tail_nodes_that_the_writer_finished_since_it_loaded(
    tmp_path, load_chain_first
):
    """A reader opened mid-run sees the unfinished tail it loaded, even after the writer
    finishes it (moving rows from ``pending`` to ``nodes``). Edges to those nodes resolve,
    and a copy of the reader saves a graph that loads."""
    from rlmflow.graph.nodes import DONE, RUNNING

    run = tmp_path / "pop"
    g = Graph()
    root = g.start("parent task", agent="default")
    work = g.append(root, Node("assistant", "launching", code="child = launch_agent('sub')"))
    work.state = RUNNING
    still = g.append(root, Node("assistant", "still running", code="pass"))
    still.state = RUNNING
    child = g.start("sub", agent="default", parent=work)  # spawn edge from a pending node
    g.save(run)

    reader = Graph.load(run, readonly=True)

    # The writer finishes `work` (but not `still`), appends nothing else, and saves.
    writer = Graph.load(run)
    writer.node(work.id).state = DONE
    writer.node(work.id).output = "launched"
    writer.save(run)
    writer.close()

    if load_chain_first:
        assert [n.text for n in reader.agent_root(root.id).nodes()] == [
            "parent task",
            "launching",
            "still running",
        ]
    edge = next(e for e in reader.edges() if e.target == child.id)
    assert reader.node(edge.source).text == "launching"

    snap = reader.copy().save(tmp_path / "snap")
    loaded = Graph.load(snap)
    # Loading turns an unfinished node back to "ready" so it can resume.
    assert [(n.text, n.state == DONE) for n in loaded.agent_root(root.id).nodes()] == [
        ("parent task", True),
        ("launching", True),
        ("still running", False),
    ]
    assert loaded.node(edge.source).text == "launching"
    reader.close()
    loaded.close()
