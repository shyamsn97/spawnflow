# Internals

## Module map

| Module                   | Responsibility                                                                                                                                                                                        |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `spawnflow/store.py`     | Lock-free content-addressed `ObjectStore` (`objects/`, `agents/`, `kv/`, `events.jsonl`) with atomic `O_CREAT \| O_EXCL` KV claims.                                                                   |
| `spawnflow/graph.py`     | `Graph`, `Agent`, `Snapshot`, `Message`, `Event`, `Usage`, `Watch`, `NodeState`. `O(1)` in-memory indexes (`_by_state`, `_children`, `_watchers`, `_spawn_keys`) and `O(1)` cached per-agent `usage`. |
| `spawnflow/stream.py`    | Per-stream live runtime state (`Stream`: active tasks, hooks, timers, event queue, thread-safe versioned `asyncio.Condition` wake).                                                                   |
| `spawnflow/hooks.py`     | Active policies (`Stop`, `Budget`, `MaxDepth`, `MaxChildren`, `MaxAlive`, `AutoResume`, `CadenceWake`, `WatchWake`).                                                                                  |
| `spawnflow/consumers.py` | Read-only observers (`LiveTree`, `TraceLogger`).                                                                                                                                                      |
| `spawnflow/flow.py`      | `Flow` scheduler, `AgentProfile`, built-in `llm_query`, mandatory-bash loop, race-free `IDLE` transitions.                                                                                            |
| `spawnflow/bash.py`      | `LocalBashRunner` and `DockerBashRunner` (`BashRunner` protocol).                                                                                                                                     |
| `spawnflow/bridge.py`    | Threaded stdlib HTTP bridge serving `spawnflow` CLI requests and dispatching host tool calls to the event loop.                                                                                       |
| `spawnflow/client.py`    | Zero-dependency `spawnflow` CLI entrypoint installed into agent `PATH`.                                                                                                                               |
| `spawnflow/llm.py`       | Provider adapters (`OpenAIClient` Responses API, `AnthropicClient`).                                                                                                                                  |

## Architecture design doc

For the full design rationale and invariants, see [`docs/internal/stream-hooks-design.md`](https://github.com/shyamsn97/rlmkit/blob/main/docs/internal/stream-hooks-design.md).
