---
name: spawnflow
description: Build, run, and inspect multi-agent systems with spawnflow (bash-native 2-state graph runtime, self-forking agents, shared KV, hooks, and built-in llm_query). Use when the user asks to orchestrate parallel agents, fork/branch agent runs, use spawnflow CLI or Python API, or inspect saved spawnflow graphs.
---

# spawnflow

`spawnflow` is a bash-native, graph-native runtime for self-replicating coding agents.
Every agent has a single tool (`bash`) and lives in a durable 2-state graph (`RUNNING ↔ IDLE`) stored on disk.

## Core Python API

```python
from pathlib import Path
from spawnflow import (
    AgentProfile,
    Budget,
    Compact,
    DockerBashRunner,
    Flow,
    Graph,
    LiveTree,
    MaxDepth,
    WatchWake,
)

g = Graph.open(Path("/tmp/my-run"))
g.spawn("lead", "Your task here. Run `spawnflow idle` when done.", name="lead", workdir=Path("."))

flow = Flow(
    profiles={
        "lead": AgentProfile(model="gpt-5.4-mini", skills=["skills/"]),
        "worker": AgentProfile(model="gpt-5.4-mini"),
    },
    hooks=[
        MaxDepth(1),
        Budget(seconds=180, usd=1.0),
        Compact(max_tokens=80_000, keep_recent=6),
    ],
    concurrency=8,
)
flow.run(g, consumers=[LiveTree()])
```

## Choosing the right pattern

1. **One-shot semantic fan-out (classification/extraction over many chunks):**
   Have the agent batch parallel `spawnflow call llm_query -` calls from Python inside bash rather than spawning heavy multi-turn children. `llm_query` is built-in and its tokens are tracked in `g.usage()`.
2. **Hierarchical delegation (parallel multi-turn workers):**
   Spawn children with `spawnflow spawn --profile worker --key <idempotent-key> "<task>"`, then run `spawnflow idle` to sleep at 0 tokens until children finish.
3. **Self-forking with shared context (explore hypotheses without re-explaining):**
   Use `spawnflow spawn --fork --key <k> "<diverging task>"` (or `agent.fork(at=sha, task=...)` in Python). Copies context zero-copy (prompt-cache friendly) and isolates the workspace (add `--shared-workdir` for read-only sharing).
4. **Managerless peer teams (shared coding / task boards):**
   Spawn N peers at top level (`g.spawn("peer", ...)`). Coordinate with atomic KV claims (`spawnflow put claim/<item> --if-absent <me>`) and direct messages (`spawnflow send <peer> "<msg>"`).
5. **Long-running sessions & watches:**
   Attach `Compact(...)` for lossless mid-run summarization, `WatchWake()` for opt-in `spawnflow watch <prefix>` wakes, and `CadenceWake(profiles={"steward": 30.0})` for periodic check-ins.

## CLI inside agent `bash`

| Command | Purpose |
| --- | --- |
| `spawnflow idle` | Transition to `IDLE` (0 tokens) when waiting on children/peers |
| `spawnflow done` | Mark this agent `DONE` permanently (terminal) |
| `spawnflow exec [--no-snapshot] <cmd>` | Run a command through `spawnflow`'s runner and record it as a graph `Node` |
| `spawnflow spawn [--fork] [--shared-workdir] [--key K] [--profile P] <task>` | Spawn or zero-copy fork a child agent |
| `spawnflow status` | List all agents (`id`, `name`, `profile`, `state`, `workdir`) |
| `spawnflow send <id\|name> <msg>` | Wake/message another agent |
| `spawnflow put <key> [--if-absent] <val>` | Write shared KV (trailing `/` appends; `--if-absent` for atomic claims) |
| `spawnflow get <key>` / `spawnflow list [prefix]` | Read shared KV |
| `spawnflow watch <prefix> [--match STR]` / `spawnflow unwatch <prefix>` | Opt-in wake on KV writes |
| `spawnflow ctx` / `spawnflow drop <i>` / `spawnflow replace <i> <text>` | Inspect or losslessly edit context |
| `spawnflow tools` / `spawnflow call <name> [json\|-]` | Invoke host Python tools (built-in: `llm_query`) |

## Inspecting saved runs offline (`spawnflow graph`)

Use the read-only `spawnflow graph <dir> <subcmd>` CLI (every subcommand supports `--json`; `<agent>` accepts `id` or `name`; `<sha>` accepts unique prefixes, `head`, `root`, `head~N`, `<sha>~N`):

```bash
spawnflow graph /tmp/my-run tree
spawnflow graph /tmp/my-run agents --state IDLE
spawnflow graph /tmp/my-run usage
spawnflow graph /tmp/my-run kv forum/
spawnflow graph /tmp/my-run get best/current
spawnflow graph /tmp/my-run history peer_0
spawnflow graph /tmp/my-run messages peer_0 --last 6
spawnflow graph /tmp/my-run diff peer_0 --stat
spawnflow graph /tmp/my-run grep -F "Traceback" --in messages,kv
```

Or in Python:

```python
from spawnflow import Graph

g = Graph.open("/tmp/my-run", readonly=True)
print(g.format_tree())
print(g.usage())
for ev in g.events():
    print(ev.seq, ev.kind, ev.agent_id)
```
