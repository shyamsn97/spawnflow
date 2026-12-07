# Injections & Context Editing

Every mutation to an agent's conversation is **lossless**: it appends a new `Snapshot` pointing to the updated list of message SHAs while preserving all prior snapshots in `agent.history`.

## Injecting messages from host code or hooks

```python
agent.inject("New requirement: also handle empty input.", reason="steer")
```

`inject()` appends a user message and transitions an `IDLE` agent back to `RUNNING`.

## Pruning & compacting context

Both agents (via `spawnflow ctx` / `spawnflow drop` / `spawnflow replace`) and host code can compact an agent's context window without losing history:

```python
agent.drop(3)                       # drop message index 3 from the active head
agent.replace(2, "[compacted log]") # replace a verbose tool output
agent.compact("Summary of turns 1..6", keep_head=1, keep_tail=6)
agent.strip_reasoning()             # strip stored reasoning items from active head
```

For automatic compaction across long runs, attach the [`Compact`](streaming.md#built-in-hooks) hook to `Flow`.
