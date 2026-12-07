# Security

## Trust model

- **`LocalBashRunner` is not a sandbox.** Agent commands run as normal local bash processes with your user permissions, filesystem, network, and environment variables. Only use `LocalBashRunner` on trusted tasks and repositories.
- **For untrusted inputs or open-ended code execution**, use `DockerBashRunner(image)` (or a custom remote `BashRunner`) so each agent executes inside an isolated container.

## Host tool boundary

- Host Python functions registered in `Flow(..., tools={...})` run in the host Python process, not inside the container.
- Only expose narrow, validated host functions when running untrusted agents in Docker.
- Always pair autonomous runs with `Budget(seconds=..., usd=..., turns=...)` and `MaxDepth` / `MaxAlive` hooks.
