# Positioning

`spawnflow` is intentionally minimal and orthogonal compared to workflow-DAG or heavy multi-agent frameworks:

- **One tool (`bash`) instead of dozens of JSON schemas**: agents write Python/shell scripts, manage files, and call the `spawnflow` CLI (`spawnflow spawn`, `spawnflow send`, `spawnflow put --if-absent`, `spawnflow call llm_query`) naturally inside bash.
- **2-state graph (`RUNNING ↔ IDLE`) instead of rigid DAGs**: agents don't permanently terminate on a single return value; an `IDLE` agent sleeps at 0 tokens and wakes on messages, child completion, KV watches, or timers.
- **Zero-copy durable history**: every snapshot is content-addressed on disk (`ObjectStore`), so forking from any historical step (`agent.fork(at=sha)`) requires zero context replay and works across process restarts.
- **Zero third-party core dependencies**: core `spawnflow` is pure Python 3.11+ stdlib (`openai` / `anthropic` are optional extras).
