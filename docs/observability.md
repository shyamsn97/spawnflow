# Observability

`spawnflow` separates **active hooks** (which can mutate state or wake agents) from **read-only consumers** (which only observe events).

## Built-in consumers

Pass consumers to `flow.run(g, consumers=[...])` or `flow.arun(g, consumers=[...])`:

- **`LiveTree()`**: renders a live terminal tree showing each agent's state, step count, token usage, and currently executing bash command (via ephemeral `tool_start` events).
- **`TraceLogger(path)`**: streams structured JSONL trace lines to `path`.

```python
from pathlib import Path
from spawnflow import AgentProfile, Flow, Graph, LiveTree, TraceLogger

g = Graph.open(Path("/tmp/obs-demo"))
g.spawn("worker", "Echo hello and run `spawnflow idle`.", name="root")
flow = Flow(profiles={"worker": AgentProfile(model="gpt-5.4-mini")})
flow.run(g, consumers=[LiveTree(), TraceLogger(Path("/tmp/obs-demo/trace.jsonl"))])
```

## Post-hoc inspection & replay

Any saved run directory can be inspected offline with `readonly=True`:

```python
from spawnflow import Graph

g = Graph.open("/tmp/obs-demo", readonly=True)
print(g.format_tree())
print("Total usage:", g.usage())
for ev in g.events():
    print(f"#{ev.seq} {ev.kind} {ev.agent_id}")
```
