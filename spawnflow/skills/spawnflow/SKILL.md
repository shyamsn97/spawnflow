---
name: spawnflow
description: Build, run, and inspect multi-agent swarms with spawnflow (lightweight harness manager on a durable graph, zero-copy forks, shared KV, first-class llm_query, and Tau-style flow.stream). Use when the user asks to orchestrate parallel coding agents, fork/branch runs, run llm_query fan-outs, or inspect saved spawnflow graphs.
---

# spawnflow

`spawnflow` is **tmux + git for coding agents**: a lightweight durable `Graph` + CLI + Tau-style `flow.stream(g)` runtime for orchestrating any coding harness (`claude`, `codex`, custom CLIs) alongside first-class `llm_query`.

## Already inside a graph?

**Delegate only through Spawnflow.** Use `spawnflow spawn` or `spawnflow spawn
--fork` (plugin: `spawnflow_spawn` or `spawnflow_fork`). Give each launch a
stable key. Never use native subagents or launch another agent executable
directly. Send and wait through Spawnflow too.

Managed harnesses and the Claude plugin capture local work automatically.
With just this skill, run local shell work through `spawnflow exec '…'` so
the command and result enter the graph. Call Spawnflow commands directly.
Skills alone cannot capture native tools or private conversation.

If `SPAWNFLOW_URL` is set, use the current graph instead of starting a new
one. Run `spawnflow --help` to discover commands and `spawnflow <command> --help`
for exact usage. Read only the relevant workflow:

- [Protocol](references/protocol.md): waiting versus finishing.
- [Delegation](references/delegation.md): fresh children versus forks.
- [Coordination](references/coordination.md): shared text (`put`, `get`, `list`), claims and watches.
- [Context](references/context.md): preserving evidence while pruning history.
- [Map-reduce](references/map-reduce.md): batching independent model calls.
- [Research](references/research.md): pair each result with the exact source tested.

## Starting a graph from Cursor, Claude Code or Codex

Start a local graph daemon with yourself as the root node, fan out real harnesses in parallel, wait, and read results back — zero Python needed:

```bash
# 1. Pin the graph; keep the exported controller credential private.
# The current checkout is captured by default; add --no-snapshot to opt out.
eval "$(spawnflow up /tmp/my-run --concurrency 4)"

# 2. Spawn parallel workers on any harness (claude[:model], codex[:model], cmd:<template>)
spawnflow spawn --harness codex:gpt-5.4 --key auth --name auth "Audit auth/ for race conditions; put findings in findings/auth"
spawnflow spawn --harness claude:opus   --key db --name db "Audit db/ for N+1 queries; put findings in findings/db"

# 3. Wait until all children finish, then inspect the graph and shut down
spawnflow wait --all
spawnflow graph /tmp/my-run kv findings/
spawnflow down /tmp/my-run
```

Or run an autonomous end-to-end swarm in one command:

```bash
spawnflow run /tmp/my-run \
  --lead claude:opus --worker codex:gpt-5.4 \
  --concurrency 4 --max-usd 5 \
  "Split this refactor across workers, run pytest, and summarize in summary/final"
```

## First-Class `llm_query` (Fast Parallel Semantic Map-Reduce)

For cheap, sub-second semantic fan-out (summarizing/classifying chunks) without booting heavy CLI processes:

```bash
# Pipe stdin + instruction
cat src/auth.py | spawnflow llm_query "List potential race conditions as JSON"

# Parallel fan-out from bash
ls chunks/*.txt | xargs -P 16 -I{} sh -c 'cat "{}" | spawnflow llm_query --model gpt-5.4-mini "Extract dates"'
```

Or from Python (automatically routes through `SPAWNFLOW_URL` and tracks tokens in `g.usage()`):

```python
from spawnflow import llm_query

summary = llm_query("Summarize this diff:\n" + diff, model="gpt-5.4-mini")
```

## Programmable Python API (Tau-Style `flow.stream(g)`)

When you need live steering, custom `Hooks`, dynamic `agent.fork(at=sha)`, or custom host tools:

```python
from pathlib import Path
from spawnflow import AgentProfile, Budget, Flow, Graph, LiveTree, MaxDepth, ShellHarness

g = Graph.open(Path("/tmp/my-run"))
g.spawn("lead", "Your task here.", name="lead", workdir=Path("."))

flow = Flow(
    profiles={
        "lead": AgentProfile(harness=ShellHarness.claude(model="opus")),
        "worker": AgentProfile(harness=ShellHarness.codex(model="gpt-5.4")),
    },
    hooks=[MaxDepth(1), Budget(seconds=300, usd=5.0)],
    concurrency=8,
)

# Drain with LiveTree or iterate live events directly:
# async for ev in flow.stream(g): ...
flow.run(g, consumers=[LiveTree()])
```

## Inspecting Saved Runs Offline (`spawnflow graph`)

```bash
spawnflow graph /tmp/my-run tree
spawnflow graph /tmp/my-run kv findings/
spawnflow graph /tmp/my-run usage
spawnflow graph /tmp/my-run messages worker_0 --last 6
spawnflow graph /tmp/my-run diff worker_0 --stat
spawnflow graph /tmp/my-run grep -F "Traceback" --in messages,kv
```
