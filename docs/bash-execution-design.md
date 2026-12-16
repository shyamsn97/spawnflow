# Portable graph execution: plugins and harnesses

The host runs local tools. **The Spawnflow Engine owns all delegation and
agent orchestration.** For example, Claude Code can read a file, edit it and
run tests natively. To ask a reviewer for help, it must launch a graph agent
through the Engine. There is no second tree of native children to mirror.

## One path for delegation

- **CLI:** `spawnflow spawn --key review 'Review the parser'` starts a fresh
  conversation. Add `--fork` to inherit history, or `--fork --at SHA` to
  branch from a specific node. Use `spawnflow send` and `spawnflow wait`
  to coordinate.
- **Python:** during a run, use the Engine-bound graph and agent handles:
  `g.spawn("worker", task, parent=alice, key="review")` or
  `alice.fork(at=sha, task=task, key="alternative")`. Offline graph operations
  prepare records for a future run; they do not execute agents.
- **Claude plugin:** `spawnflow_spawn`, `spawnflow_fork`, `spawnflow_send`
  and `spawnflow_wait` are MCP interfaces to the same Engine. Both launch
  tools require `task` and a stable `key`.

The Engine applies launch policies and schedules the child. Keys are scoped
to the parent: retry a launch with the same key to recover the same child,
even if the first reply was lost. Use a new key for different work.

## What the host controls

The [local Claude Code plugin](../plugins/claude) connects an interactive
session to the controller pinned by `spawnflow up`. Follow the
[launch instructions](cli.md#interactive-claude-code). Capture begins with
the first prompt; `/spawnflow:run` is optional. Hooks report visible prompts,
tool calls, results, failures and final replies. The Engine does not schedule
the interactive controller as a worker.

With the controller environment present, `PreToolUse` denies `Agent` and
`Task` locally before execution, even when the server is unreachable. A
denial has no automatic side effects: it neither runs the native tool nor
submits a replacement. Delegation requires an explicit Engine request.

For managed sessions, Spawnflow starts the CLI and captures visible local
tool activity from its event stream. Managed Claude Code disables native
delegation. Codex is asked to disable `multi_agent` and `multi_agent_v2`;
Pi starts with `--no-extensions`. These host-specific controls are not a
sandbox. They do not control arbitrary subprocesses or custom CLIs. A
skill alone supplies guidance, not hooks or automatic capture.

## What survives the session

`Agent.append()` records completed work without executing it. A step can
contain several calls, with IDs connecting inputs to outputs and outcomes.
`spawnflow exec` instead validates the live attachment and working directory,
runs Bash locally and submits the result. If the enclosing harness already
captures Bash, it owns the observation. A lost acknowledgement is not a
reason to run the command again.

Use `agent.messages(at=sha)` and `agent.read_file(path, at=sha)` to inspect
saved data without replaying commands. A failed test with a recorded result
is a useful fork point. A recorded capture gap blocks forks through that gap;
an explicit historical fork also requires a saved tree at the selected node.
Tracked runs snapshot external as well as managed workspaces by default.
See [snapshot policy and opt-outs](node_model.md#workspace-snapshots).

`agent.fork(at=sha, profile="bash", task="Try another fix")` restores those
files in a separate directory and starts a fresh session when scheduled.
The destination sees the selected history and new task, not subsequent
edits or the parent's private session. Unsupported tool batches become
labelled observations, not executable calls. The stored messages stay
unchanged. Agent forks share live KV; [graph checkpoints](node_model.md#graph-checkpoints)
let you branch the team and its keys together.

## Offline verification

The [portable example](../examples/graph/07_portable.py) reopens a graph and
continues an earlier native `Read` in Bash without a provider key:

```bash
uv run --frozen python examples/graph/07_portable.py
uv run --frozen pytest -q tests/test_portable_history.py tests/test_native_streams.py \
  tests/test_claude_plugin.py tests/test_mcp.py tests/test_controller_exec.py
```

The history regressions cover structured call storage, rendering `Read` as
evidence and avoiding stale trees when capture is skipped. Hook payloads,
MCP requests and scripted provider streams exercise delegation denial,
explicit child launches and history transfer offline. These fixtures do not
establish parity with live host versions.
