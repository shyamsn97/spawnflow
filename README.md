# spawnflow

<p align="center">
  <a href="https://pypi.org/project/spawnflow/"><img src="https://img.shields.io/pypi/v/spawnflow.svg?label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/shyamsn97/spawnflow/pkgs/container/spawnflow"><img src="https://img.shields.io/badge/ghcr.io-spawnflow-2496ED?logo=docker&logoColor=white" alt="Docker" /></a>
</p>

**spawnflow is a graph-native, bash-native runtime for multi-agent systems.** Every agent has a single tool (`bash`) and lives in a durable 2-state graph (`RUNNING ↔ IDLE`) backed by a content-addressed filesystem store. Agents spawn children, coordinate through atomic KV claims and direct messages, invoke host tools (including built-in `llm_query`), and branch from any historical snapshot via zero-copy `fork()`.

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
<br /><b>Rewind and fork.</b> Branch any agent from any historical snapshot via <code>agent.fork(at=sha)</code> with isolated workspaces and zero context replay.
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

A `Graph` holds agents, snapshots, and a shared KV store on disk. A `Flow` drives `RUNNING` agents with a single `bash` tool until all agents are `IDLE` (or a hook stops the stream).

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

### Streaming, Steering, and Forking

Use `flow.stream(g, until=...)` to observe durable `Event`s as they land, inject messages, or fork any agent from any snapshot:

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

Every agent has one tool (`bash`) and a pre-installed `spawnflow` CLI bridged to the live `Graph`:

| Command                                                                      | What it does                                                                                |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `spawnflow idle`                                                             | Transition to `IDLE` (0 tokens) when finished or waiting on children/peers                  |
| `spawnflow spawn [--fork] [--shared-workdir] [--key K] [--profile P] <task>` | Spawn a child agent (idempotent on `--key`; `--fork` clones your current context zero-copy) |
| `spawnflow status`                                                           | List all agents (`id`, `name`, `profile`, `state`, `workdir`)                               |
| `spawnflow send <id\|name> <msg>`                                            | Send a message to an agent (wakes it if `IDLE`)                                             |
| `spawnflow put <key-or-prefix/> [--if-absent] <val>`                         | Write to shared KV (trailing `/` appends; `--if-absent` for atomic claims)                  |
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

## External Harnesses (`ClaudeCodeDriver`, `CodexDriver`, `ACPDriver`)

Mix external CLI/ACP coding agents with built-in bash agents in the same `Flow` — every driver gets `SPAWNFLOW_URL`, `SPAWNFLOW_AGENT_ID`, and `spawnflow` on `PATH`:

```python
from spawnflow import ACPDriver, AgentProfile, ClaudeCodeDriver, CodexDriver, Flow

flow = Flow(
    profiles={
        "lead": AgentProfile(driver=ClaudeCodeDriver()),
        "coder": AgentProfile(driver=CodexDriver()),
        "acp": AgentProfile(driver=ACPDriver(["claude-code-acp"])),
        "fast": AgentProfile(model="gpt-5.4-mini"),  # built-in bash driver
    }
)
```

## Hooks & Read-Only Consumers

- **Active Hooks** (`hooks=[...]`): enforce policy and wake agents via 5 duck-typed seams (`start`, `before_step`, `before_launch`, `after_event`, `end`).
  - Built-ins: `Budget(tokens=..., usd=..., seconds=..., turns=..., scope=...)`, `Compact(max_tokens=..., max_chars=..., max_messages=...)`, `MaxDepth`, `MaxChildren`, `MaxAlive`, `AutoResume`, `CadenceWake`, `WatchWake`, `Stop`.
- **Read-Only Consumers** (`consumers=[...]`): observe events without mutating the graph.
  - Built-ins: `LiveTree()`, `TraceLogger(path)`.

## Agent Skills (`SKILL.md`)

- **For Claude Code / Cursor / Codex:** `spawnflow` bundles its own `SKILL.md` (`skills/spawnflow/SKILL.md`). After installing, symlink it with:
  ```bash
  mkdir -p ~/.claude/skills && ln -s "$(spawnflow skill path)" ~/.claude/skills/spawnflow
  ```
- **For `spawnflow` agents:** pass `skills=[".claude/skills", "path/to/SKILL.md"]` on `AgentProfile(...)`. Only a compact `<available_skills>` catalog is added to the system prompt; agents read the full `SKILL.md` via `bash` on demand.

## Development

```bash
uv run pytest -q
uv run ruff check spawnflow tests
uv run ruff format --check spawnflow tests
```

See [`docs/internal/stream-hooks-design.md`](docs/internal/stream-hooks-design.md) for the full architecture spec.
