# spawnflow

<p align="center">
  <a href="https://pypi.org/project/spawnflow/"><img src="https://img.shields.io/pypi/v/spawnflow.svg?label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/shyamsn97/spawnflow/pkgs/container/spawnflow"><img src="https://img.shields.io/badge/ghcr.io-spawnflow-2496ED?logo=docker&logoColor=white" alt="Docker" /></a>
</p>

**spawnflow is a graph-native, bash-native runtime for multi-agent systems.** The Spawnflow Engine handles all delegation and orchestration. Agents use Bash or a coding harness's native local tools, coordinate through atomic KV claims and direct messages, and fork from saved history.

<table>
<tr>
<td width="50%" valign="top">
<a href="examples/needle/"><img src="docs/static/graphs/needle.gif" alt="A lead fans out to searchers and their results flow back" width="100%" /></a>
<br /><b>Fan-out.</b> A lead splits 100 files into batches, spawns parallel <code>searcher</code> agents via <code>spawnflow spawn</code>, and sleeps at 0 tokens until they report back.
<br /><a href="examples/needle/filesystem.py"><code>examples/needle/filesystem.py</code></a>
</td>
<td width="50%" valign="top">
<a href="examples/coding/boids/"><img src="docs/static/boids/graph.gif" alt="Three peers coordinate on a shared KV board" width="100%" /></a>
<br /><b>Peers without a manager.</b> Three peers coordinate in one workspace using atomic KV claims (<code>spawnflow put --if-absent</code>) and <code>spawnflow send</code>.
<br /><a href="examples/coding/boids/boids.py"><code>examples/coding/boids/boids.py</code></a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="examples/patterns/review.py"><img src="docs/static/graphs/review.gif" alt="Author and reviewer alternate via spawnflow send" width="100%" /></a>
<br /><b>Review loop.</b> <code>spawnflow send</code> wakes an <code>IDLE</code> peer with critique; it revises and replies.
<br /><a href="examples/patterns/review.py"><code>examples/patterns/review.py</code></a>
</td>
<td width="50%" valign="top">
<a href="examples/shepherd/"><img src="docs/static/graphs/shepherd.gif" alt="Zero-copy forks branch from an earlier snapshot" width="100%" /></a>
<br /><b>Rewind and fork.</b> Use <code>agent.fork(at=sha)</code> to start a fresh session with the selected history and a separate copy of its saved files.
<br /><a href="examples/shepherd/shepherd.py"><code>examples/shepherd/shepherd.py</code></a>
</td>
</tr>
</table>

Other runnable patterns in [`examples/patterns/`](examples/patterns/): [`peers.py`](examples/patterns/peers.py) (decentralized `spawnflow send`), [`board.py`](examples/patterns/board.py) (atomic `--if-absent` task board), [`fork_explore.py`](examples/patterns/fork_explore.py) (self-forking with shared context via `spawnflow spawn --fork`), and [`compact_long.py`](examples/patterns/compact_long.py) (lossless `Compact` hook).

## Install

```bash
pip install "spawnflow[openai]"      # with OpenAI models
pip install "spawnflow[anthropic]"   # with Anthropic models
pip install "spawnflow[all]"         # all providers
```

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for the models you use.

> **`LocalBashRunner` is not a sandbox.** Agent bash commands run locally with your filesystem and credentials. For untrusted workloads, pass `runner=DockerBashRunner("python:3.12-slim")` to `Flow`.

## Quickstart

A `Graph` holds agents, snapshots, and a shared KV store on disk. A `Flow` submits the run to the Engine. These profiles use the default single-tool `bash` harness.

```python
from pathlib import Path
from spawnflow import AgentProfile, Budget, Flow, Graph, LiveTree, MaxDepth

g = Graph.open(Path("/tmp/spawnflow-demo"))
g.spawn(
    "lead",
    "Spawn two `worker` agents via `spawnflow spawn --profile worker` to write haikus "
    "to `spawnflow put haikus/a ...` and `spawnflow put haikus/b ...`, then `spawnflow idle`.",
    name="lead",
)

flow = Flow(
    profiles={
        "lead": AgentProfile(model="gpt-5.4-mini"),
        "worker": AgentProfile(model="gpt-5.4-mini"),
    },
    hooks=[MaxDepth(1), Budget(seconds=120, usd=1.0)],
    concurrency=4,
)

flow.run(g, consumers=[LiveTree()])
print(g.format_tree())
```

### Sharing results

Use `put`, `get` and `list` for shared text. Give related entries the same ID
so agents can browse scores without loading every solution:

```python
g.put("solutions/t01", "answer = 42\n")
g.put("scores/t01", "0.81")
print(g.list("scores/"))
print(g.get("solutions/t01"))
```

These are ordinary keys, not a required schema. An agent fork shares the same
keys. A [graph fork](docs/node_model.md#graph-checkpoints) gets an independent
copy as of the checkpoint. Keep binary or large artifacts in files; a path
stored as text does not copy the file.

### Streaming, Steering, and Forking

Use `flow.stream(g, until=...)` to observe durable `Event`s as they land, inject messages, or fork an agent from a saved snapshot:

```python
import asyncio
from pathlib import Path
from spawnflow import AgentProfile, Budget, Flow, Graph

async def main() -> None:
    g = Graph.open(Path("/tmp/spawnflow-stream"))
    root = g.spawn("worker", "Write a plan in plan.txt, then `spawnflow idle`.", name="root")
    flow = Flow(
        profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
        hooks=[Budget(seconds=60)],
    )

    async for ev in flow.stream(g):
        print(f"#{ev.seq} {ev.kind} agent={ev.agent_id}")

    # Zero-copy fork from the root's latest snapshot into a fresh workspace
    branch = root.fork(name="branch_a", workdir=Path("/tmp/spawnflow-stream-branch"))
    branch.inject("Implement step 1 of plan.txt, then `spawnflow idle`.")
    await flow.arun(g)

asyncio.run(main())
```

## Inside an Agent's `bash`

Use the `spawnflow` CLI on `PATH` to reach the live Engine. Launch every subagent with `spawnflow spawn`, a live Engine-bound Python call (`g.spawn(..., parent=agent)` or `agent.fork(...)`), or the [Claude plugin](#claude-code-plugin) MCP tools. Never use a host's native subagent tools.

| Command                                                                      | What it does                                                                                |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `spawnflow idle`                                                             | Transition to `IDLE` (0 tokens) when finished or waiting on children/peers                  |
| `spawnflow spawn [--fork [--at SHA]] [--key K] [--profile P] <task>`        | Start fresh or fork from your history. Reuse the same key on retries to get the same child. |
| `spawnflow wait <id\|name>`                                                 | Wait for a child to become `IDLE` or `DONE`                                                 |
| `spawnflow status`                                                           | List all agents (`id`, `name`, `profile`, `state`, `workdir`)                               |
| `spawnflow send <id\|name> <msg>`                                            | Send a message to an agent (wakes it if `IDLE`)                                             |
| `spawnflow put <key-or-prefix/> [--if-absent] [text]`                        | Share text from arguments or stdin (trailing `/` appends; `--if-absent` claims a key)       |
| `spawnflow get <key>` / `spawnflow list [prefix]`                            | Read shared KV                                                                              |
| `spawnflow watch <prefix> [--match STR]` / `spawnflow unwatch <prefix>`      | Opt-in wake when matching KV keys are written                                               |
| `spawnflow ctx` / `spawnflow drop <i>` / `spawnflow replace <i> <text>`      | Inspect or losslessly edit your own context window                                          |
| `spawnflow tools` / `spawnflow call <name> [json\|-]`                        | Discover and invoke host Python tools (built-in: `llm_query`)                               |

### Built-in `llm_query` & Custom Host Tools

Any sync or async Python function passed in `Flow(..., tools={...})` is exposed to agents via `spawnflow call <name> '{"arg": ...}'` (or `spawnflow call <name> -` for stdin). `llm_query` is registered by default for fast one-shot sub-LLM calls (and its token usage is recorded durably into `g.usage()`):

```python
from spawnflow import AgentProfile, Flow

def add(a: int, b: int) -> int:
    return a + b

flow = Flow(
    profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
    tools={"add": add},  # `llm_query` is also included by default
)
```

## External harnesses

Mix managed coding CLIs with Bash agents in the same `Flow`:

```python
from spawnflow import ACPHarness, AgentProfile, Flow, ShellHarness

flow = Flow(
    profiles={
        "lead": AgentProfile(harness=ShellHarness.claude()),
        "coder": AgentProfile(harness=ShellHarness.codex()),
        "acp": AgentProfile(harness=ACPHarness(["claude-code-acp"])),
        "fast": AgentProfile(model="gpt-5.4-mini"),
    }
)
```

Managed Claude Code disables native delegation, Codex is asked to disable `multi_agent` and `multi_agent_v2`, and Pi runs with `--no-extensions`. The adapters capture visible native tool calls and results. These controls are not a sandbox for arbitrary processes or custom CLIs.

### Claude Code plugin

With `spawnflow` installed on `PATH`, start in the workspace you want to track. Use a new graph directory and the absolute path to this checkout's [local plugin](plugins/claude):

```bash
(
  eval "$(spawnflow up /tmp/new-run --default-harness claude)"
  claude --plugin-dir /absolute/path/to/plugins/claude
  spawnflow down
)
```

Capture starts with the first prompt; `/spawnflow:run` is optional. The plugin denies native `Agent` and `Task` calls before execution without starting a replacement. Use `spawnflow_spawn` or `spawnflow_fork` with a task and a stable key, then `spawnflow_send` or `spawnflow_wait`. These MCP tools use the same Engine as the [CLI](docs/cli.md).

Try the [Claude-to-Bash handoff](examples/graph/08_claude_plugin.py) with `uv run --frozen python examples/graph/08_claude_plugin.py` (requires Claude Code sign-in; usage may be billed). Claude delegates a file hash to a Spawnflow worker and exits. A Bash fork verifies the saved file against the worker's reply, even after the original file changes. [Run details and local test](docs/cli.md#claude-to-bash-handoff).

Tracked runs snapshot workspaces by default, including external checkouts and eligible untracked files. Use `--no-snapshot` on `up` or `run`, or set `snapshot_workdir=False` on `Flow` or `AgentProfile`. See [snapshot policy](docs/node_model.md#workspace-snapshots) and the [offline cross-harness example](examples/graph/07_portable.py).

## Hooks & Read-Only Consumers

- **Active Hooks** (`hooks=[...]`): enforce policy and wake agents via 5 duck-typed seams (`start`, `before_step`, `before_launch`, `after_event`, `end`).
  - Built-ins: `Budget(tokens=..., usd=..., seconds=..., turns=..., scope=...)`, `Compact(max_tokens=..., max_chars=..., max_messages=...)`, `MaxDepth`, `MaxChildren`, `MaxAlive`, `AutoResume`, `CadenceWake`, `WatchWake`, `Stop`.
- **Read-Only Consumers** (`consumers=[...]`): observe events without mutating the graph.
  - Built-ins: `LiveTree()`, `TraceLogger(path)`.

## Guidance and agent skills

Use `spawnflow --help` and `spawnflow <command> --help` for CLI usage.
Profiles default to a short lifecycle protocol. Choose `"none"`, `"minimal"`,
`"full"` or an exact list of [guidance sections](docs/prompt_customization.md):

```python
from spawnflow import AgentProfile, ShellHarness

lead = AgentProfile(
    harness=ShellHarness.claude(),
    system="Review the patch and summarize findings.",
    guidance=["protocol", "delegation", "coordination"],
)
print(lead.preview_prompt("Review the parser."))
```

For on-demand [skills](docs/skills.md), pass `skills=["path/to/SKILL.md"]`
on a profile. To install the bundled skill and references for an external
harness, run `spawnflow skill install --target claude` (or `cursor` / `codex`).

## Development

```bash
uv run pytest -q
uv run ruff check spawnflow tests
uv run ruff format --check spawnflow tests
```

See [`docs/internal/stream-hooks-design.md`](docs/internal/stream-hooks-design.md) for the full architecture spec.
