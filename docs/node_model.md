# Graph & Storage

`spawnflow` stores every run as a lock-free, content-addressed directory on disk (`ObjectStore`).

## Directory layout

```text
<run_dir>/
  objects/<2-hex>/<sha>   # immutable JSON/bytes: blob, message, tree, snapshot
  agents/<agent_id>.json  # mutable head pointer, state, cached usage, watches, meta
  kv/<key-path>.json      # shared KV entries (atomic O_CREAT | O_EXCL for --if-absent)
  events.jsonl            # append-only pointer log (seq, kind, agent_id, sha, data)
  extra_usage.json        # durable out-of-band usage (e.g. llm_query calls)
```

## Core types

- **`Graph`**: owns `ObjectStore` plus `O(1)` in-memory indexes (`_by_state`, `_children`, `_watchers`, `_spawn_keys`). Open with `Graph.open(path)` or `Graph.open(path, readonly=True)`.
- **`Agent`**: lightweight handle over an agent record (`id`, `name`, `profile`, `parent_id`, `workdir`, `state`, `head`, `history`, `messages()`, `usage`, `children()`, `subtree()`).
- **`Snapshot`**: immutable commit in an agent's history (`sha`, `parent`, `op`, `state`, `message_shas`, `tree_sha`, `usage`, `ts`, `meta`).
- **`Message`**: immutable conversation message (`sha`, `role`, `text`, `all_tool_calls`, `call_id`, `reasoning_items`, `usage`).
- **`Usage`**: `input_tokens`, `output_tokens`, `cached_tokens`, `cost_usd`. Cached incrementally on each agent record (`O(1)` read) and aggregated by `g.usage()`.
- **`Event`**: 7 durable kinds (`spawn`, `fork`, `step`, `message`, `edit`, `put`, `state`) plus 2 ephemeral live events (`step_start`, `tool_start`).
