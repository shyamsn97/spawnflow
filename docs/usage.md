# Usage

`spawnflow` separates **durable state** (`Graph`) from **execution** (`Flow`).

## 1. Create a `Graph` and spawn agents

A `Graph` is backed by a directory on disk (`ObjectStore`). Every spawn, step, message, KV write, and fork is persisted immediately.

```python
from pathlib import Path
from spawnflow import AgentProfile, Budget, Flow, Graph, MaxDepth

g = Graph.open(Path("/tmp/my-run"))
root = g.spawn(
    "lead",
    "Inspect the files in this directory, write summary.txt, then run `spawnflow idle`.",
    name="lead",
    workdir=Path("."),
)
```

## 2. Configure a `Flow`

`Flow` maps profile names to `AgentProfile`s, runs active `hooks`, and exposes host Python `tools` (including built-in `llm_query`):

```python
flow = Flow(
    profiles={
        "lead": AgentProfile(model="gpt-5.4-mini"),
        "worker": AgentProfile(model="gpt-5.4-mini"),
    },
    hooks=[MaxDepth(1), Budget(seconds=120, usd=1.0)],
    concurrency=8,
)

flow.run(g)
print(g.format_tree())
print(g.usage())
```

## 3. Built-in `llm_query` and custom host tools

Pass any sync or async Python function in `Flow(..., tools={...})`. Agents discover them with `spawnflow tools` and call them with `spawnflow call <name> '{"arg": ...}'` (or `spawnflow call <name> -` via stdin).

`llm_query(prompt, model=..., system=...)` is registered by default for fast one-shot sub-LLM calls (e.g., parallel chunk classification/extraction), and its token usage is recorded durably into `g.usage()`.

```python
async def fetch_metric(name: str) -> dict:
    return {"name": name, "value": 42}

flow = Flow(
    profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
    tools={"fetch_metric": fetch_metric},
)
```

## 4. Streaming and zero-copy forking

Use `flow.stream(g, until=...)` to react to `Event`s as they land, inject messages, or fork any agent from any historical snapshot:

```python
import asyncio
from pathlib import Path
from spawnflow import AgentProfile, Flow, Graph

async def main() -> None:
    g = Graph.open(Path("/tmp/fork-demo"))
    root = g.spawn("worker", "Draft plan.txt, then `spawnflow idle`.", name="root")
    flow = Flow(profiles={"worker": AgentProfile(model="gpt-5.4-mini")})

    async for ev in flow.stream(g):
        print(ev.seq, ev.kind, ev.agent_id)

    branch = root.fork(name="attempt_2", workdir=Path("/tmp/fork-demo-b2"))
    branch.inject("Try an alternative approach in plan.txt, then `spawnflow idle`.")
    await flow.arun(g)

asyncio.run(main())
```

## 5. Inspecting a saved run

Reopen any run directory read-only at any time:

```python
from spawnflow import Graph

g = Graph.open("/tmp/my-run", readonly=True)
print(g.format_tree())
for ev in g.events():
    print(ev.seq, ev.kind, ev.agent_id)
```
