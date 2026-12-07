# Runners & Sandboxing

Agent `bash` commands are executed by a `BashRunner` passed to `Flow(..., runner=...)`.

## `LocalBashRunner` (default)

Runs bash commands as local subprocesses in each agent's `workdir`, with `SPAWNFLOW_URL` and `SPAWNFLOW_AGENT_ID` set and `rlm` on `PATH`. Fast and zero-overhead for trusted local workloads.

## `DockerBashRunner`

Runs each bash command inside a Docker container with the agent's `workdir` mounted and the `rlm` client binary mounted read-only (`/spawnflow/bin:ro`), bridging back to the host via `host.docker.internal`:

```python
from spawnflow import AgentProfile, DockerBashRunner, Flow

flow = Flow(
    profiles={"worker": AgentProfile(model="gpt-5.4-mini")},
    runner=DockerBashRunner("python:3.12-slim"),
)
```

## Custom `BashRunner`

Any object implementing `async def run(self, workdir, command, *, env, timeout, bin_dir) -> tuple[str, int]` can be passed as `runner=...` (for example, to execute commands in Modal, Fly, or remote SSH sandboxes).
