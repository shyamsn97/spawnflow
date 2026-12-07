# Control

`Flow` exposes live control methods for hooks and host code while a stream is running:

- **`flow.wake(agent)`**: schedule an `IDLE` or `RUNNING` agent immediately.
- **`flow.stop(g)`**: cleanly stop the active stream for graph `g`.
- **`flow.call_later(delay_s, callback)`**: schedule a timer on the active stream's event loop (auto-cancelled when the stream exits).
- **`flow.add_hook(hook)` / `flow.remove_hook(hook)` / `flow.has_hook(cls)`**: manage hooks dynamically.
- **`await flow.wait_for(g, predicate)`**: await a graph condition without polling.

## Limits & Budgets

```python
from spawnflow import AgentProfile, Budget, Flow, MaxAlive, MaxChildren, MaxDepth

flow = Flow(
    profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
    hooks=[
        MaxDepth(2),
        MaxChildren(10),
        MaxAlive(16),
        Budget(seconds=300, usd=2.0, turns=100),
    ],
    concurrency=8,
)
```

## Forking & Rewinding

Any agent can be forked from its current head or any historical snapshot `sha`:

```python
snap = agent.history[1]  # pick any earlier snapshot
branch = agent.fork(at=snap.sha, name="branch_1", workdir="/tmp/branch_1")
branch.inject("Take the left corridor instead, then `spawnflow idle`.")
```

- **Zero-copy context**: the fork points at the exact same content-addressed message SHAs.
- **Workspace restore**: if the snapshot has a `tree_sha` (saved via `agent.record()`), `fork()` restores those files into `workdir`.
- **Watch isolation**: forked agents start with `watch=[]` so they don't inherit parent KV watches unintentionally.
