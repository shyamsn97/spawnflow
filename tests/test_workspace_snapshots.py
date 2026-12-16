"""Tests for shadow-git workspace snapshots and consistent managed-workdir defaults."""

import os
import subprocess
from pathlib import Path

from spawnflow import AgentProfile, Flow, Graph, LLMResponse, ObjectStore
from spawnflow.graph.store import MAX_FILE_BYTES, SKIP_DIRS


def test_respects_gitignore_skip_dirs_nested_graph_and_nested_git_repos(tmp_path: Path) -> None:
    work = tmp_path / "project"
    store = ObjectStore(work / "runs" / "current")
    src = work / "src"
    src.mkdir(parents=True)
    (src / "keep.py").write_text("keep")
    (work / ".gitignore").write_text("*.log\nbuild/\n")
    (work / "debug.log").write_text("ignored by gitignore")
    (work / "build").mkdir()
    (work / "build" / "out.o").write_text("ignored dir")

    for name in SKIP_DIRS:
        if name == ".git":
            continue
        nested = src / name / "nested"
        nested.mkdir(parents=True)
        (nested / "ignored").write_text("ignore")

    # Nested empty git repo must not break `git add -A`
    sub = work / "subrepo"
    sub.mkdir()
    subprocess.run(["git", "init", "--quiet", str(sub)], check=True)
    (sub / "inner.txt").write_text("inner")

    # Also verify a real git repo in `work` itself is untouched
    subprocess.run(["git", "init", "--quiet", str(work)], check=True)

    tree = store.snapshot_dir(work)
    assert len(tree) == 40
    assert set(store.read_tree(tree)) == {".gitignore", "src/keep.py"}
    assert store.snapshot_dir(work) == tree


def test_preserves_exec_bits_symlinks_and_detects_atomic_replacements(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "graph")
    work = tmp_path / "project"
    work.mkdir()
    path = work / "file"
    path.write_bytes(b"old")
    script = work / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o755)
    (work / "alias").symlink_to("file")

    first = store.snapshot_dir(work)
    # Atomic replacement with identical size and mtime must still be detected
    original = path.stat()
    replacement = work / "temp"
    replacement.write_bytes(b"new")
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)

    second = store.snapshot_dir(work)
    assert second != first
    assert store.get_bytes(store.read_tree(first)["file"]) == b"old"
    assert store.get_bytes(store.read_tree(second)["file"]) == b"new"

    # Restore into a fresh dir and verify bytes, permissions, and symlinks
    dst = tmp_path / "restored"
    (dst / "stale").parent.mkdir(parents=True, exist_ok=True)
    (dst / "stale").write_text("should be removed")
    store.restore_tree(second, dst)
    assert not (dst / "stale").exists()
    assert (dst / "file").read_bytes() == b"new"
    assert os.access(dst / "run.sh", os.X_OK)
    assert (dst / "alias").is_symlink() and os.readlink(dst / "alias") == "file"


def test_tree_tracks_membership_and_size_limit_across_workspaces(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "graph")
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()

    empty = store.snapshot_dir(left)
    (right / "other").write_text("other")
    other = store.snapshot_dir(right)

    path = left / "file"
    path.write_bytes(b"x" * MAX_FILE_BYTES)
    added = store.snapshot_dir(left)
    assert set(store.read_tree(added)) == {"file"}

    path = path.rename(left / "renamed")
    renamed = store.snapshot_dir(left)
    assert set(store.read_tree(renamed)) == {"renamed"}

    # Growing past MAX_FILE_BYTES drops the file from the tree without ingesting it
    path.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    assert store.snapshot_dir(left) == empty

    path.write_bytes(b"x" * MAX_FILE_BYTES)
    assert store.snapshot_dir(left) == renamed

    path.unlink()
    assert store.snapshot_dir(left) == empty
    assert store.snapshot_dir(right) == other
    assert ObjectStore(store.root).snapshot_dir(right) == other


def test_legacy_json_tree_and_readonly_git_reads(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "graph")
    # Legacy tree stored in objects/ remains readable and restorable
    blob_sha = store.put_bytes(b"legacy-data")
    legacy_tree = store.put_obj("tree", {"files": {"a.txt": blob_sha}})
    assert store.read_tree(legacy_tree) == {"a.txt": blob_sha}
    dst = tmp_path / "legacy_dst"
    store.restore_tree(legacy_tree, dst)
    assert (dst / "a.txt").read_bytes() == b"legacy-data"

    # Shadow git trees remain readable when the store is opened readonly
    work = tmp_path / "work"
    work.mkdir()
    (work / "hello.txt").write_text("world")
    git_tree = store.snapshot_dir(work)
    ro = ObjectStore(tmp_path / "graph", readonly=True)
    files = ro.read_tree(git_tree)
    assert ro.get_bytes(files["hello.txt"]) == b"world"


def test_snapshot_workdir_defaults_for_managed_vs_external_workspaces(tmp_path: Path) -> None:
    g = Graph.open(tmp_path / "graph")
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    (ext_dir / "existing.txt").write_text("external")

    managed = g.spawn("worker", "managed task", name="m")
    external = g.spawn("worker", "external task", name="e", workdir=ext_dir)
    opted_out = g.spawn("worker", "no snap", name="optout", snapshot_workdir=False)
    opted_in = g.spawn("worker", "yes snap", name="optin", workdir=ext_dir, snapshot_workdir=True)

    assert managed.head.tree_sha is not None
    assert external.head.tree_sha is None
    assert opted_out.head.tree_sha is None
    assert opted_in.head.tree_sha is not None

    # A tracked Flow opts in external workspaces, unlike standalone graph operations.
    class Script:
        async def complete(self, model, system, messages, tools, *, store):
            return LLMResponse(
                text="",
                tool_call={"id": "c1", "command": "echo v2 > file.txt && spawnflow idle"},
            )

    Flow({"worker": AgentProfile(model="test")}, llm=Script()).run(g)
    assert g.agent("m").read_file("file.txt", at=g.agent("m").head.sha).strip() == "v2"
    assert external.read_file("file.txt", at=external.head.sha).strip() == "v2"
