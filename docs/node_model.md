# Graph & Storage

`spawnflow` stores every run in a content-addressed directory on disk
(`ObjectStore`). During a run the Spawnflow Engine is the single writer
and owns all delegation and orchestration.

## Shared text

Use the graph directly for notes, source code and JSON text. You don't need
to manage object IDs or write to the storage directories.

```python
from spawnflow import Graph

g = Graph.open("runs/main")
key, written = g.put("notes/", "Smaller batches avoided OOM.")
assert written and g.get(key) == "Smaller batches avoided OOM."
for entry in g.list("notes/"):
    print(entry["key"], entry["value"])
```

`put` replaces an exact key. A trailing `/` generates a new key.
`g.put("claims/t01", "alice", if_absent=True)` returns `("claims/t01", False)`
if someone already claimed it. `get` returns `None` for a missing key.

Keep large or binary artifacts in files. A path in a value is just text:
the file travels with a fork only if captured separately, for example in a
[workspace snapshot](#workspace-snapshots).

## Directory layout

```text
<run_dir>/
  objects/<2-hex>/<sha>   # immutable JSON/bytes: message, snapshot, legacy blobs
  git/                    # shadow bare git repo for workspace trees & blobs
  workdirs/               # managed directories, possibly shared by multiple agents
  checkpoints/<sha>       # published graph checkpoint pointers
  lineage.json            # source graph, checkpoint SHA and event sequence (forks only)
  agents/<agent_id>.json  # mutable head pointer, state, cached usage, watches, meta
  kv/<key-path>.json      # shared KV entries (atomic O_CREAT | O_EXCL for --if-absent)
  events.jsonl            # append-only pointer log (seq, kind, agent_id, sha, data)
  extra_usage.json        # durable out-of-band usage (e.g. llm_query calls)
```

## Core types

- **`Graph`**: owns `ObjectStore` plus `O(1)` in-memory indexes (`_by_state`, `_children`, `_watchers`, `_spawn_keys`). Open with `Graph.open(path)` or `Graph.open(path, readonly=True)`.
- **`Agent`**: lightweight handle over an agent record (`id`, `name`, `profile`, `parent_id`, `workdir`, `state`, `head`, `history`, `messages()`, `usage`, `steps`, `turns`, `children()`, `subtree()`). `steps` counts every step node, including a recorded tool batch. `turns` counts harness rounds closed by `commit_step`.
- **`Node`** (alias `Snapshot`): immutable commit in an agent's history (`sha`, `parent`, `op`, `state`, `message_shas`, `tree_sha`, `usage`, `ts`, `meta`).
- **`Message`**: immutable conversation message (`sha`, `role`, `text`, `all_tool_calls`, `call_id`, `outcome`, `reasoning_items`, `usage`).
- **`Usage`**: `input_tokens`, `output_tokens`, `cached_tokens`, `cost_usd`. `total_tokens` is input plus output. Cached tokens stay on the record and are not added again, because some providers already include them in input. Agent totals are cached on the agent record (`O(1)` read). `g.usage()` adds unattributed `llm_query` usage; `g.usage(agents)` sums only those agents.
- **`Event`**: 8 durable kinds (`spawn`, `fork`, `step`, `message`, `edit`, `put`, `state`, `restore`) plus 2 ephemeral live events (`step_start`, `tool_start`).

## Recording and inspecting work

`Agent.append()` records a completed observation as one `step` node. It
doesn't run a tool or change the agent's state. Use `agent.inject()` for
a new instruction instead. For example, given an existing agent `alice`:

```python
read = alice.append(
    tool="Read", input={"file_path": "state"}, output="broken", call_id="r1"
)
failed = alice.append("pytest -q", "2 failed\n", exit_code=1, source_id="test-1")
print(alice.messages(at=failed.sha))
```

`record` is an alias for `append`. Retrying the same observation with the
same agent-scoped `source_id` returns the original node; a conflicting
payload raises an error. `calls=[...]` records an ordered batch as one
step. Each call has a unique `id`, `name`, JSON `input`, text `output`
and optional `outcome`. A result's `call_id` identifies the call; `outcome`
can include exit status, errors and truncation.

## Agent forks

Use `g.spawn("worker", task, parent=alice, key="review")` for a fresh
child or `alice.fork(at=failed.sha, task=task, key="retry")` to branch.
For live launches use **Engine-bound handles** so the same launch policies
and parent-scoped keys apply as in the [CLI and plugin](cli.md#delegating-work).
Offline calls prepare agents on disk; the Engine runs them when scheduled.

An explicit `at` must be in the agent's history and have a saved workspace
tree. Forking across a recorded gap (`node.meta["gaps"]`) is rejected,
but an earlier complete node remains usable. An observed test failure
is not a gap. The branch shares the selected message prefix, restores
the tree in a separate directory and starts a fresh harness session.
The parent keeps its head. Both agents see the same live KV.

Use `alice.read_file("state", at=read.sha)` to require the captured file.
An explicit historical read never falls back to today's workspace.
See the [runnable cross-harness example](../examples/graph/07_portable.py).

## Graph checkpoints

`sha = g.checkpoint()` saves the offline graph. `alt = g.fork(at=sha, into="runs/alt")`
restores it into a new directory. The fork starts with the keys and values at
`sha`; later writes in either graph stay local. In contrast, `agent.fork()`
keeps both agents in the same graph with live shared keys.

`g.workspaces()` groups agent IDs by resolved
workdir; every group gets a single copy in the fork. See [Graph checkpoints and
workspace forks](graph-fork-design.md) for external directory consent and the
difference between an agent fork and a graph fork.

## Workspace snapshots

Workspace snapshots are stored in a private shadow bare git repository at `<run_dir>/git`, separate from any `.git` repository inside an agent's workspace. Each workspace gets its own persistent git index (`<run_dir>/git/indexes/<hash>`) so Git's C stat cache skips unchanged files and only hashes edits.

- **Standalone, offline operations**: `Graph.spawn()` and `Agent.append()` snapshot only managed directories (`<run_dir>/workdirs/...`) by default. Pass `snapshot_workdir=True` or `False` to override that operation. Offline team checkpoints still require explicit `include_external` consent.
- **Tracked runs**: `spawnflow up` (including the Claude plugin), `spawnflow run` and `Flow` snapshot managed and external workspaces by default, including eligible untracked files. Starting a run does not add snapshots to earlier nodes.
- **Opt out**: use `--no-snapshot` on `up` or `run`, or `Flow(..., snapshot_workdir=False)` for the whole run, including children. Use `AgentProfile(snapshot_workdir=False)` for one profile or `spawnflow exec --no-snapshot` for one explicit execution. A narrower setting cannot re-enable a disabled run.
- **Missing trees**: a skipped execution snapshot does not reuse the previous step's files. Context-only changes can inherit a tree. A node with no `tree_sha` still has a transcript but cannot be selected for an explicit historical fork.
- **Ignore rules & limits**: respects workspace `.gitignore` files plus built-in excludes (`SKIP_DIRS`), skips nested git repositories and any graph directory nested inside the workspace, and excludes regular files larger than `MAX_FILE_BYTES` (1 MiB) before staging.
- **Fidelity**: preserves file bytes, executable bits (`chmod +x`), and symlinks when restoring a historical snapshot via `agent.fork(at=sha)`.
- **Compatibility**: legacy trees written to `objects/` remain readable and restorable alongside git tree SHAs.
