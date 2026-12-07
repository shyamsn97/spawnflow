# rlmflow

<p align="center">
  <a href="https://pypi.org/project/rlmflow/"><img src="https://img.shields.io/pypi/v/rlmflow.svg?label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/shyamsn97/rlmflow/pkgs/container/rlmflow"><img src="https://img.shields.io/badge/ghcr.io-rlmflow-2496ED?logo=docker&logoColor=white" alt="Docker" /></a>
</p>

**rlmflow is a graph-native, bash-native runtime for multi-agent systems.** Every agent has a single tool (`bash`) and lives in a durable 2-state graph (`RUNNING ↔ IDLE`) backed by a content-addressed filesystem store. Agents spawn children, coordinate through atomic KV claims and direct messages, invoke host tools (including built-in `llm_query`), and branch from any historical snapshot via zero-copy `fork()`.

<table>
<tr>
<td width="50%" valign="top">
<a href="examples/needle/"><img src="docs/static/graphs/needle.gif" alt="A lead fans out to searchers and their results flow back" width="100%" /></a>
<br /><b>Fan-out.</b> A lead splits 100 files into batches, spawns parallel <code>searcher</code> agents via <code>rlm spawn</code>, and sleeps at 0 tokens until they report back.
<br /><a href="examples/needle/filesystem.py"><code>examples/needle/filesystem.py</code></a>
</td>
<td width="50%" valign="top">
<a href="examples/coding/boids/"><img src="docs/static/boids/graph.gif" alt="Three peers coordinate on a shared KV board" width="100%" /></a>
<br /><b>Peers without a manager.</b> Three peers coordinate in one workspace using atomic KV claims (<code>rlm put --if-absent</code>) and <code>rlm send</code>.
<br /><a href="examples/coding/boids/boids.py"><code>examples/coding/boids/boids.py</code></a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="examples/patterns/review.py"><img src="docs/static/graphs/review.gif" alt="Author and reviewer alternate via rlm send" width="100%" /></a>
<br /><b>Review loop.</b> <code>rlm send</code> wakes an <code>IDLE</code> peer with critique; it revises and replies.
<br /><a href="examples/patterns/review.py"><code>examples/patterns/review.py</code></a>
</td>
<td width="50%" valign="top">
<a href="examples/shepherd/"><img src="docs/static/graphs/shepherd.gif" alt="Zero-copy forks branch from an earlier snapshot" width="100%" /></a>
<br /><b>Rewind and fork.</b> Branch any agent from any historical snapshot via <code>agent.fork(at=sha)</code> with isolated workspaces and zero context replay.
<br /><a href="examples/shepherd/shepherd.py"><code>examples/shepherd/shepherd.py</code></a>
</td>
</tr>
</table>

Other runnable patterns in [`examples/patterns/`](examples/patterns/): [`peers.py`](examples/patterns/peers.py) (decentralized `rlm send`) and [`board.py`](examples/patterns/board.py) (atomic `--if-absent` task board).

## Install

```bash
pip install "rlmflow[openai]"      # with OpenAI models
pip install "rlmflow[anthropic]"   # with Anthropic models
pip install "rlmflow[all]"         # all providers
```

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for the models you use.

> **`LocalBashRunner` is not a sandbox.** Agent bash commands run locally with your filesystem and credentials. For untrusted workloads, pass `runner=DockerBashRunner("python:3.12-slim")` to `Flow`.

## Quickstart

A `Graph` holds agents, snapshots, and a shared KV store on disk. A `Flow` drives `RUNNING` agents with a single `bash` tool until all agents are `IDLE` (or a hook stops the stream).

```python
from pathlib import Path
from rlmflow import AgentProfile, Budget, Flow, Graph, LiveTree, MaxDepth

g = Graph.open(Path("/tmp/rlmflow-demo"))
g.spawn(
    "lead",
    "Spawn two `worker` agents via `rlm spawn --profile worker` to write haikus "
    "to `rlm put haikus/a ...` and `rlm put haikus/b ...`, then `rlm idle`.",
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
from rlmflow import AgentProfile, Budget, Flow, Graph

async def main() -> None:
    g = Graph.open(Path("/tmp/rlmflow-stream"))
    root = g.spawn("worker", "Write a plan in plan.txt, then `rlm idle`.", name="root")
    flow = Flow(
        profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
        hooks=[Budget(seconds=60)],
    )

    async for ev in flow.stream(g):
        print(f"#{ev.seq} {ev.kind} agent={ev.agent_id}")

    # Zero-copy fork from the root's latest snapshot into a fresh workspace
    branch = root.fork(name="branch_a", workdir=Path("/tmp/rlmflow-stream-branch"))
    branch.inject("Implement step 1 of plan.txt, then `rlm idle`.")
    await flow.arun(g)

asyncio.run(main())
```

## Inside an Agent's `bash`

Every agent has one tool (`bash`) and a pre-installed `rlm` CLI bridged to the live `Graph`:

| Command | What it does |
| --- | --- |
| `rlm idle` | Transition to `IDLE` (0 tokens) when finished or waiting on children/peers |
| `rlm spawn [--key K] [--profile P] <task>` | Spawn a child agent (idempotent on `--key`) |
| `rlm status` | List all agents (`id`, `name`, `profile`, `state`, `workdir`) |
| `rlm send <id\|name> <msg>` | Send a message to an agent (wakes it if `IDLE`) |
| `rlm put <key-or-prefix/> [--if-absent] <val>` | Write to shared KV (trailing `/` appends; `--if-absent` for atomic claims) |
| `rlm get <key>` / `rlm list [prefix]` | Read shared KV |
| `rlm watch <prefix> [--match STR]` / `rlm unwatch <prefix>` | Opt-in wake when matching KV keys are written |
| `rlm ctx` / `rlm drop <i>` / `rlm replace <i> <text>` | Inspect or losslessly edit your own context window |
| `rlm tools` / `rlm call <name> [json\|-]` | Discover and invoke host Python tools (built-in: `llm_query`) |

### Built-in `llm_query` & Custom Host Tools

Any sync or async Python function passed in `Flow(..., tools={...})` is exposed to agents via `rlm call <name> '{"arg": ...}'` (or `rlm call <name> -` for stdin). `llm_query` is registered by default for fast one-shot sub-LLM calls (and its token usage is recorded durably into `g.usage()`):

```python
from rlmflow import AgentProfile, Flow

def add(a: int, b: int) -> int:
    return a + b

flow = Flow(
    profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
    tools={"add": add},  # `llm_query` is also included by default
)
```

## Hooks & Read-Only Consumers

- **Active Hooks** (`hooks=[...]`): enforce policy and wake agents via 5 duck-typed seams (`start`, `before_step`, `before_launch`, `after_event`, `end`).
  - Built-ins: `Budget(tokens=..., usd=..., seconds=..., turns=..., scope=...)`, `MaxDepth`, `MaxChildren`, `MaxAlive`, `AutoResume`, `CadenceWake`, `WatchWake`, `Stop`.
- **Read-Only Consumers** (`consumers=[...]`): observe events without mutating the graph.
  - Built-ins: `LiveTree()`, `TraceLogger(path)`.

## Development

```bash
uv run pytest -q
uv run ruff check rlmflow tests
uv run ruff format --check rlmflow tests
```

See [`docs/internal/stream-hooks-design.md`](docs/internal/stream-hooks-design.md) for the full architecture spec.
