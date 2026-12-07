# Internals

## Module map

| Module | Responsibility |
| --- | --- |
| `rlmflow/store.py` | Lock-free content-addressed `ObjectStore` (`objects/`, `agents/`, `kv/`, `events.jsonl`) with atomic `O_CREAT \| O_EXCL` KV claims. |
| `rlmflow/graph.py` | `Graph`, `Agent`, `Snapshot`, `Message`, `Event`, `Usage`, `Watch`, `NodeState`. `O(1)` in-memory indexes (`_by_state`, `_children`, `_watchers`, `_spawn_keys`) and `O(1)` cached per-agent `usage`. |
| `rlmflow/stream.py` | Per-stream live runtime state (`Stream`: active tasks, hooks, timers, event queue, thread-safe versioned `asyncio.Condition` wake). |
| `rlmflow/hooks.py` | Active policies (`Stop`, `Budget`, `MaxDepth`, `MaxChildren`, `MaxAlive`, `AutoResume`, `CadenceWake`, `WatchWake`). |
| `rlmflow/consumers.py` | Read-only observers (`LiveTree`, `TraceLogger`). |
| `rlmflow/flow.py` | `Flow` scheduler, `AgentProfile`, built-in `llm_query`, mandatory-bash loop, race-free `IDLE` transitions. |
| `rlmflow/bash.py` | `LocalBashRunner` and `DockerBashRunner` (`BashRunner` protocol). |
| `rlmflow/bridge.py` | Threaded stdlib HTTP bridge serving `rlm` CLI requests and dispatching host tool calls to the event loop. |
| `rlmflow/client.py` | Zero-dependency `rlm` CLI entrypoint installed into agent `PATH`. |
| `rlmflow/llm.py` | Provider adapters (`OpenAIClient` Responses API, `AnthropicClient`). |

## Architecture design doc

For the full design rationale and invariants, see [`docs/internal/stream-hooks-design.md`](https://github.com/shyamsn97/rlmkit/blob/main/docs/internal/stream-hooks-design.md).
