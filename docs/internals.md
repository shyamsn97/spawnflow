# Internals

`Flow`, `Server(graph)` and `spawnflow up` attach to one service per Engine
home. Only `spawnflow/api/app.py` hosts it. Importing the package, inspecting a
saved graph, or forking a snapshot offline does not launch a service.

## Where a turn runs

1. `client/daemon.py` discovers the service or serializes cold start.
   `client/flow.py` describes profiles and hooks. `client/client.py` binds the
   caller's existing graph handles and consumes the run stream.
2. `api/routes.py` authenticates and translates HTTP requests.
   `engine/engine.py` owns graph registrations, references and run lifetimes.
   A CLI pin outlives the command; a finite run ends at quiescence.
3. `engine/scheduler.py` rotates among ready graphs. A turn needs a free
   global slot, a matching worker and room under the run and profile limits.
   `engine/hooks.py` applies policies from `hooks/` before another dispatch.
4. `worker/worker.py` receives assignments on a streaming HTTP POST.
   `api/protocol.py` encodes supported harnesses. Built-in shell and standard
   bash profiles use the shared worker. Python harnesses, injected clients,
   tools and custom runners stay in their registering process. They use the
   same scheduler and lease protocol.
5. `engine/commands.py` handles agent commands; `engine/turns.py` validates
   results against the live attempt and commits through `graph/`. The
   filesystem writer guard covers both offline edits and live ownership.
   `engine/events.py` serves bounded SSE subscriptions with durable replay.
   `consumers/` renders events without scheduling work.

## Operational boundaries

Discovery uses `$SPAWNFLOW_DAEMON_HOME/daemon.json` (default `~/.spawnflow`).
For an explicit service, configure `SPAWNFLOW_ENGINE_URL` and
`SPAWNFLOW_ENGINE_TOKEN`. These are distinct from the graph-scoped
`SPAWNFLOW_URL` passed to agent commands. Treat the graph URL as a secret.
The trust boundary is one user with shared filesystem access, not a
multi-tenant sandbox. The service inherits its launch environment. Configure
`SPAWNFLOW_CAPACITY` before launch (default eight).

If a run registers a Python `before_launch` hook, an async tool that creates
a child should use `await asyncio.to_thread(g.spawn, profile, task, parent=a)`.
The session loop must stay free to answer the Engine's approval request.
Ordinary synchronous tools already run in a thread. Built-in limits do not
need a round trip to Python.

The graph store is not a transactional database. A pending marker in
`.attempts/` identifies a turn interrupted by service failure. On reopen, the
Engine checks committed attempt IDs against the event log. An unconfirmed
running agent is parked in `IDLE`; check external effects before injecting a
message to resume. A committed result can be acknowledged again without
charging usage twice. External commands and training submissions themselves
are not exactly-once.

## Verification

`tests/test_shared_engine.py` races independent clients and injects mail
through the CLI. `tests/test_engine.py` exercises capacity, fairness, recovery
and callback reentry. `tests/test_graph_binding.py` covers writer fencing and
handle refresh. `tests/test_example_runs.py` uses scripted models and local
training results to exercise the real example entry points without credentials.
