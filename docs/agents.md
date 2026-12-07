# Agents

Every agent in `spawnflow` is a node in a `Graph` with a single tool (`bash`) and two states: **`RUNNING`** and **`IDLE`**.

## Two-state lifecycle (`RUNNING ↔ IDLE`)

- **`RUNNING`**: scheduled by `Flow` up to `concurrency`. On each turn, the model calls `bash`, `spawnflow` executes the command in the agent's `workdir` (with `SPAWNFLOW_URL` and `SPAWNFLOW_AGENT_ID` set), and commits the `(assistant, tool)` messages as an atomic `Snapshot`.
- **`IDLE`**: sleeps at **0 tokens and 0 active tasks**. An agent enters `IDLE` by running `spawnflow idle` in bash (or if it fails to call `bash` 3 times in a row).

An `IDLE` agent wakes automatically (transitions back to `RUNNING`) when:

1. Another agent or host code sends it a message (`spawnflow send` / `agent.inject(...)`).
1. All of its spawned children have become `IDLE` (child-idle wake).
1. A `WatchWake` hook matches a KV key written to a prefix the agent registered with `spawnflow watch`.
1. A `CadenceWake` or custom hook explicitly calls `flow.wake(agent)`.

## Common coordination patterns

- **Fan-out / delegation** (`examples/needle/filesystem.py`): a lead spawns workers via `spawnflow spawn --profile searcher --key batch_N ...` and runs `spawnflow idle` to sleep until workers finish.
- **Peer messaging** (`examples/patterns/peers.py`, `examples/patterns/review.py`): equal top-level agents talk directly via `spawnflow send <name> "<msg>"`.
- **Atomic task board** (`examples/patterns/board.py`, `examples/coding/boids/boids.py`): peers claim tasks or files atomically with `spawnflow put claim/<name> --if-absent <me>`.
- **One-shot sub-LLM fan-out**: agents batch parallel `spawnflow call llm_query -` calls from Python/bash without spawning full multi-turn child agents.
- **Zero-copy branching** (`examples/shepherd/shepherd.py`): host code or a hook forks an agent at any snapshot via `agent.fork(at=sha, workdir=...)`.
