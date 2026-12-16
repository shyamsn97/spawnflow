"""File snapshots in a private bare Git repository. No agent or graph state."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import tempfile
from pathlib import Path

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
MAX_FILE_BYTES = 1024 * 1024
EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _run(
    repo: Path | None,
    *args: str,
    workdir: Path | None = None,
    index: Path | None = None,
    data: bytes | None = None,
) -> bytes:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    if tmp := os.environ.get("TMPDIR"):
        env["TMPDIR"] = tmp
    if repo is not None:
        env["GIT_DIR"] = str(repo)
    if workdir is not None:
        env["GIT_WORK_TREE"] = str(workdir)
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=workdir,
            env=env,
            input=data,
            capture_output=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git is required for workspace snapshots") from exc
    if proc.returncode:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args[:2])} failed: {err}")
    return proc.stdout


def _init(repo: Path) -> None:
    if (repo / "HEAD").is_file():
        return
    _run(None, "init", "--bare", "--quiet", str(repo))
    exclude = repo / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    exclude.write_text(
        "".join(f"{name}/\n" for name in sorted(SKIP_DIRS) if name != ".git"),
        encoding="utf-8",
    )
    (repo / "indexes").mkdir(exist_ok=True)


def snapshot(repo: Path, workdir: Path, *, exclude: Path) -> str:
    """Use a persistent index per directory without touching a user's checkout."""
    workdir = workdir.resolve()
    index = repo / "indexes" / hashlib.sha256(os.fsencode(workdir)).hexdigest()[:16]
    if not workdir.is_dir() or workdir == exclude or not any(workdir.iterdir()):
        index.unlink(missing_ok=True)
        return EMPTY_TREE_SHA
    _init(repo)

    def run(*args: str, data: bytes | None = None) -> bytes:
        return _run(repo, *args, workdir=workdir, index=index, data=data)

    paths = ["--", "."]
    if exclude.is_relative_to(workdir):
        paths.append(f":(exclude,literal){exclude.relative_to(workdir).as_posix()}")
    raw = run("ls-files", "--others", "--modified", "--exclude-standard", "-z", *paths)
    oversized = []
    for item in raw.split(b"\0"):
        if not item:
            continue
        rel = os.fsdecode(item)
        if rel.endswith("/"):
            paths.append(f":(exclude,literal){rel.rstrip('/')}")
            continue
        try:
            st = (workdir / rel).lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            if st.st_size > MAX_FILE_BYTES:
                paths.append(f":(exclude,literal){rel}")
                oversized.append(item)
        elif not stat.S_ISLNK(st.st_mode):
            paths.append(f":(exclude,literal){rel}")
    if oversized:
        run("update-index", "--force-remove", "-z", "--stdin", data=b"\0".join(oversized) + b"\0")
    run("add", "-A", *paths)
    return run("write-tree").decode("ascii").strip()


def read_blob(repo: Path, sha: str) -> bytes:
    try:
        return _run(repo, "cat-file", "blob", sha)
    except RuntimeError as exc:
        raise KeyError(f"missing object {sha}") from exc


def read_tree(repo: Path, sha: str) -> dict[str, str]:
    if sha == EMPTY_TREE_SHA:
        return {}
    if not (repo / "HEAD").is_file():
        raise KeyError(f"missing tree {sha}")
    raw = _run(repo, "ls-tree", "-r", "-z", sha)
    files = {}
    for entry in raw.split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            _, kind, blob = meta.decode("ascii").split()
            if kind == "blob":
                files[os.fsdecode(path)] = blob
    return files


def restore(repo: Path, sha: str, dst: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "index"
        _run(repo, "read-tree", sha, workdir=dst, index=index)
        _run(repo, "checkout-index", "-a", "-f", workdir=dst, index=index)


def retain(repo: Path, trees: set[str], *, source: Path | None = None) -> None:
    """Pin all roots under one Git ref, optionally importing their reachable objects."""
    roots = sorted(trees - {EMPTY_TREE_SHA})
    if not roots:
        return
    _init(repo)
    if source is not None:
        # Write a self-contained pack without buffering all file bytes in Python.
        _run(
            source,
            "pack-objects",
            "--revs",
            str(repo / "objects" / "pack" / "pack"),
            data="".join(f"{sha}\n" for sha in roots).encode("ascii"),
        )
    entries = "".join(f"040000 tree {sha}\t{sha}\n" for sha in roots)
    root = _run(repo, "mktree", data=entries.encode("ascii")).decode("ascii").strip()
    _run(repo, "update-ref", f"refs/spawnflow/trees/{root}", root)
