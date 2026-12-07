# spawnflow for coding agents

- Writing code that uses spawnflow: the [README](README.md) has the usage, and [`docs/`](docs) the details.
- Architecture & internals: [`docs/internals.md`](docs/internals.md) and [`docs/internal/stream-hooks-design.md`](docs/internal/stream-hooks-design.md).

Working on spawnflow itself:

- `uv run pytest -q`, `uv run ruff check spawnflow tests`, `uv run ruff format spawnflow tests`.
- Don't regenerate `uv.lock` unless asked.
- Docs are in `docs/`; the README's code must run against the current API.
