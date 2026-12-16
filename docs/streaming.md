# Streaming & Hooks

`flow.stream(g, until=..., hooks=...)` is the primary async execution primitive. `flow.arun(g)` and `flow.run(g, consumers=...)` are thin wrappers over it.

## Streaming events

```python
async for ev in flow.stream(g, until=lambda e: e.kind == "put" and e.data.get("key") == "answer/final"):
    print(f"#{ev.seq} {ev.kind} agent={ev.agent_id} data={ev.data}")
```

`until` is a predicate on durable `Event`s. When it returns `True`, the stream stops cleanly after yielding that event. If omitted, the stream runs until all agents are `IDLE` and no hooks wake any agent.

## Active Hooks (5 duck-typed seams)

Hooks enforce policy and wake agents. Implement any subset of these 5 methods:

| Seam                                            | Called when                      | Can do                                                               |
| ----------------------------------------------- | -------------------------------- | -------------------------------------------------------------------- |
| `start(g, flow)`                                | Stream starts                    | Register timers (`flow.call_later`), initial setup                   |
| `before_step(agent, g, flow)`                   | Before an agent's LLM call       | Inspect budget/state; raise `Stop` or put agent idle                 |
| `before_launch(parent, profile, task, g, flow)` | Before `spawnflow spawn`         | Enforce depth/width/alive limits (return `False` or raise to reject) |
| `after_event(ev, g, flow)`                      | After each durable `Event` lands | Wake agents (`flow.wake`), fork branches, stop stream                |
| `end(g, flow)`                                  | Stream finishes                  | Cleanup or summary logging                                           |

### Built-in hooks

- **`Budget(tokens=..., usd=..., seconds=..., turns=..., root=...)`**: stops a scheduled round when any cap is hit. `turns` counts harness rounds closed by `commit_step`, not individual model responses or recorded tool batches. Each in-flight round reserves a slot in the graph or subtree budget until it commits or is cancelled. Only the worker taking the last slot receives the turn warning. A spent token or dollar cap allows one wrap-up round. `llm_query` is charged to the calling agent; a whole-graph budget also includes usage with no agent.
- **`Compact(max_tokens=80_000, max_chars=..., max_messages=..., keep_head=1, keep_recent=6)`**: losslessly summarizes older turns via `flow.llm_query` in `before_step` without splitting `(assistant, tool)` pairs or losing prior snapshots.
- **`MaxDepth(n)`**: blocks `spawnflow spawn` deeper than `n`.
- **`MaxChildren(n)`**: caps children per parent agent.
- **`MaxAlive(n)`**: caps total simultaneously `RUNNING` agents.
- **`WatchWake(min_gap=...)`**: wakes `IDLE` agents whose `spawnflow watch <prefix> [--match STR]` matches a `put` event (excluding the author, with optional coalescing gap).
- **`CadenceWake(profiles={"steward": 30.0})`**: periodically wakes `IDLE` agents of matching profiles via `flow.call_later`.
- **`AutoResume(max_retries=...)`**: resumes agents on transient errors.
- **`Stop`**: exception a hook can raise to halt the current stream cleanly.
