# spawnflow docs

The Spawnflow Engine handles all delegation and orchestration. Keep local
tools native, but launch subagents only with `spawnflow spawn` (optionally
`--fork --at SHA`), live Engine-bound Python calls or the Claude plugin's
MCP tools.

## Start here

- [Usage](usage.md): `Graph`, `AgentProfile`, `Flow`, host tools (`llm_query`), streaming, forking, and Docker runners.
- [Agents](agents.md): the agent lifecycle, Bash execution and coordination patterns.
- [Command line](cli.md): launch, message and wait for agents, or inspect saved graphs.
- [Interactive Claude Code](cli.md#interactive-claude-code): load the local plugin and capture visible work from the first prompt.

## Guides

- [Streaming & Hooks](streaming.md): `flow.stream(g, until=...)`, active hooks (`Budget`, `MaxDepth`, `WatchWake`, `CadenceWake`), and live steering.
- [Control](control.md): budgets, depth/width limits, timers, forking, and custom host tools.
- [Graph & Storage](node_model.md): `Graph`, `Agent`, `Snapshot`, `Event`, `Usage`, and the content-addressed `ObjectStore`.
- [Observability](observability.md): read-only consumers (`LiveTree`, `TraceLogger`), event replay, and readonly graph inspection.
- [Runners & Sandboxing](runtimes.md): `LocalBashRunner`, `DockerBashRunner`, and implementing custom `BashRunner`s.
- [Security](security.md): trust model, Docker isolation, and host tool boundaries.
- [Prompt Customization](prompt_customization.md): choose guidance, set caller instructions and preview delivery.
- [Injections & Context Editing](injections.md): `agent.inject()`, `drop()`, `replace()`, and `strip_reasoning()`.
- [Skills](skills.md): loading `SKILL.md` files into agent profiles.

## Examples & Internals

- [Shepherd walkthrough](shepherd.md): branch from a saved Sokoban position with `fork(at=sha)`.
- [Example results](example_results.md): verified v2 runs across needle, peers, review, board, boids, shepherd, and OOLONG.
- [Positioning](positioning.md): how spawnflow compares to other agent frameworks.
- [Internals](internals.md): the scheduler, bridge, event loop, and disk layout.
- [Graph checkpoints and workspace forks](graph-fork-design.md): retry a team from a saved point while preserving shared workdirs inside each branch.
- [Portable graph execution](bash-execution-design.md): how the Engine coordinates agents, captures native tool results and transfers history between harnesses.
- [Offline Python example](../examples/graph/07_portable.py): continue from a saved `Read` in Bash without a provider key.
