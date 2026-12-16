# Graph checkpoints and workspace forks

**Status: implemented for offline graphs.** Use `agent.fork(at=node.sha)` to
branch one conversation inside the current graph. Use `g.checkpoint()` and
`g.fork(at=sha, into=...)` to branch the whole team into a new graph.

**Preserve sharing within a branch. Never restore over another branch.**
An agent owns its conversation, a workspace owns its files, and a graph
records which agents share which workspaces. To retry a team's work, fork
the graph at a checkpoint instead of rewinding one writer in place.

## The conflict we're solving

Alice and Bob work in the same directory. Alice saves node A1 with `app.py`.
Bob adds `test_app.py`, records B1 and publishes `tests/ready=yes`. Alice
hasn't taken another turn. We checkpoint the team at C, then Bob edits the
test again.

- **Fork Alice at A1:** her new directory contains `app.py` only. Bob keeps
  his edits. This is still the same graph, so Alice's fork sees the **live**
  `tests/ready` key. It's a new experiment, not a rewind of the team.
- **Restore each agent's head into the shared directory:** restoring A1 last
  deletes Bob's test. Restoring B1 last happens to work, but neither head
  necessarily captures the directory at C. Restore order must not matter.
- **Fork the graph at C:** both agents in the new graph see the first version
  of the test and `tests/ready=yes`. They share one new directory. Bob's
  later edit stays in the original graph. Changing the key in either graph
  no longer changes it in the other.

The checkpoint must capture **the directory at C**, even if no agent's last
node describes it. A node's `tree_sha` records a view of the files, not who
wrote them. Sharing a directory still allows concurrent writers to conflict;
use separate workspaces for competing edits. A checkpoint isn't a merge.

## Host API

```python
from spawnflow import Graph

g = Graph.open("runs/main")
lead = g.spawn("lead", "Coordinate the implementation.", name="lead")
coder = g.spawn("coder", "Implement the parser.", parent=lead, name="coder")
tester = g.spawn("tester", "Test the parser.", parent=lead, name="tester")

# Before dispatch, or between runs when all writers have stopped.
sha = g.checkpoint()
tester.inject("Start with integration tests.")

alt = g.fork(at=sha, into="runs/unit-first")
assert alt.agent("coder").workdir == alt.agent("tester").workdir
assert alt.agent("coder").workdir != coder.workdir
alt.agent("tester").inject("Start with unit tests.")
```

`checkpoint()` returns a **string**. `g.checkpoints()` lists published
checkpoints and `g.get_checkpoint(sha)` returns the saved records as a dict.
`fork` requires a checkpoint SHA (or unique prefix) and a **new** destination.
It returns an offline `Graph`; it never starts a worker or modifies the
source's agent heads, KV or workdirs. Forking twice creates two independent
graphs. Use `flow.run(alt)` with the required profiles to continue. No
in-place reset, automatic merge or fork at an arbitrary event in v1.
See the [equivalent commands](cli.md#branching-offline).

Keep today's defaults: a top-level spawn gets a fresh directory, a regular
child shares its parent's directory, and an agent fork gets a separate one
unless explicitly shared. This keeps the [review loop](../examples/patterns/review.py)
collaborative and [Shepherd](../examples/shepherd/shepherd.py) branches separate.

## Workspace identity

`g.workspaces()` groups agent IDs by resolved `Path` on demand. There is
no persistent workspace ID or registry to keep in sync with `agent.workdir`.
Each checkpoint stores a list of groups, each with its members and one tree.

- Resolve existing paths under the graph writer lock. Two agents using the
  same directory, including via symlink aliases, belong to one group.
- Different directories with identical contents stay separate even if
  their Git tree SHAs match. Deduplicate bytes, not writable directories.
- Reject overlapping roots such as `repo/` and `repo/src/` in v1. Restoring
  them independently would silently change which edits are visible. Report
  both paths and the affected agents. A later version can model subdirectories
  as offsets within one root.
- Capture managed directories by default. Require explicit checkpoint consent
  for each external root, e.g. `g.checkpoint(include_external=[repo])`.
  Reject missing or unapproved roots rather than guessing from a previous
  turn's `snapshot_workdir` flag. A graph checkpoint is a separate capture
  request; it does not change the [per-turn policy](node_model.md).
- Restore even opted-in external workspaces **inside the new graph**. Never
  check out over a user's repository. Keep the existing snapshot exclusions
  and size limit; this is not a backup of ignored files, `.git`, dependencies
  or large artifacts. An empty tree is valid; an unavailable tree is not.

## What a checkpoint contains

Store a versioned `checkpoint` object in `objects/`. Keep Git responsible
for workspace trees and blobs, not a second history of the graph directory.
For the example above, the manifest logically contains:

```text
version: 1
source_graph: runs/main
event_seq: 17
agents:      alice -> record(head=A1), bob -> record(head=B1)
workspaces:  [{agents: [alice, bob], tree_sha: tree_at_C}]
kv:          tests/ready -> entry(value=yes, author=bob, ts=...)
extra_usage: cumulative out-of-band usage
```

Store full agent records by immutable reference, including IDs, names,
profiles, parents, watches, spawn keys, state, counters and application
metadata. Preserve KV authors and timestamps as well as values. Rebuild
indexes from these records, not by replaying `events.jsonl`: tags and watch
changes don't all emit events. Capture hashes the event log to verify its
prefix on restore. The first capture walks prior nodes to protect historical
trees; later captures stop at previously protected heads.

## Capture a consistent point

**V1 is offline.** Require exclusive graph ownership, no bound Engine and no
unresolved `.attempts/*.pending` markers. An agent marked `RUNNING` can be
ready for dispatch without executing a turn. It is active writers that matter.
The [graph writer lock](internals.md) serializes graph mutations, not shell
processes. The caller must stop detached jobs and other filesystem writers.

1. Acquire the writer lock, refresh records, validate workspace roots and
   permissions, and record the durable event sequence.
2. Snapshot each distinct workspace once using `ObjectStore.snapshot_dir`.
   Capture the agent records, KV entries and usage under the same lock.
   Abort on missing or malformed records; don't silently skip them.
3. Store the immutable manifest and protect its Git objects. Publish a
   `checkpoints/<sha>` marker atomically **last**. Only published checkpoints
   can be forked. A failed capture may leave unreferenced objects, never a
   partially usable checkpoint. Release ownership on every exit.

**Later, live checkpoints** need a per-graph scheduling barrier: stop new
assignments, let active leases and outstanding tool callbacks finish, then
block mutations while capturing. Don't block callbacks needed to finish a
turn. On timeout or uncertain worker termination, fail without publishing
and release the barrier. Other graphs should continue running. An event
sequence alone is not evidence that a workspace was stable.

## Materialize an independent graph

1. Validate the manifest and references, reject an existing destination or
   one overlapping the source graph or its workspaces, and build in a fresh
   sibling staging directory. Reserve the destination against competing forks.
2. Copy the durable event prefix through `event_seq` and the immutable objects
   needed by the captured records, history and events, including historical
   Git trees and legacy JSON trees. Do not copy the source's live indexes,
   locks, pending attempts or newer events. The fork must remain usable if
   the source is moved or deleted. A self-contained copy costs more than an
   agent fork; don't promise zero-copy graph forks.
3. Restore each group once into `workdirs/<group number>/`. Rebind all
   members to the same **final** path. Preserve agent IDs
   within the new graph so watches, parents, KV authors and spawn keys agree.
   Restore KV and accounting, then rebuild graph indexes.
4. If a restored workspace differs from an agent's last `tree_sha`, append
   a branch-local `restore` node and corresponding event. Keep its old head
   as parent, reuse messages and state, and charge no turn or usage. Thus
   Alice's new head sees Bob's test, while reading A1 still shows only `app.py`.
   Keep `DONE` agents done. Record source graph, checkpoint SHA and sequence
   as lineage; continue event numbering after the copied prefix.
5. Validate before publishing the staged graph with a same-filesystem rename
   that does not replace another destination. On failure clean up only the
   staging area owned by this operation. Return a newly opened graph.

**Retention:** a `tree_sha` in JSON is invisible to Git garbage collection.
Both stores pin retained trees under `refs/spawnflow/trees/`, including
older node trees. Do not prune the private Git repository manually:
uncaptured turns since the last checkpoint may not be protected yet.

## Boundaries and migration

- `read_file(path, at=sha)` never falls back to a newer live file.
  `agent.fork(at=sha)` requires a saved tree and a separate, empty destination.
  Omit `at` for a current fork that can copy live files if no tree exists.
- Restore graph state, not running processes. Reset leases, timers and
  in-memory unread cursors. Never resume a source harness session via agent
  or parent metadata. Start from recorded messages in a fresh session, or
  refuse execution if the harness cannot reconstruct the requested context.
  The caller supplies profiles, hooks and tools again.
- No sandbox or deterministic replay guarantee. Absolute paths, symlinks,
  remote services and background processes can still reach shared resources.
  A branch does not undo an API call or refund usage. Re-running a tool may
  repeat its external effects.

## Acceptance checks

1. Reproduce A1/B1/C above, reverse agent iteration order, and verify both
   forks restore the same files. Change a file and KV key in one fork; the
   other fork and source must not change.
2. Test aliased paths, equal trees in different roots, empty directories,
   overlapping roots, missing trees, external opt-in and a preexisting target.
3. Reopen the fork without the source. Verify historical reads, event prefix,
   usage, topology, watches, idempotent spawn keys and `DONE` state. Confirm
   a fresh harness never receives the source's session ID.
4. Race a checkpoint with an Engine writer and two forks targeting the same
   destination. Inject failures during capture and restore. No partial
   checkpoint, overwritten destination or leaked writer lock is acceptable.
5. With thousands of nodes and many agents sharing a few directories, count
   snapshot and checkout calls. Each should run once per distinct workspace,
   not once per agent. Measure history transfer separately from capture.
