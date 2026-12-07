# spawnflow docs

## Start here

- [Usage](usage.md): `Graph`, `AgentProfile`, `Flow`, host tools (`llm_query`), streaming, forking, and Docker runners.
- [Agents](agents.md): the 2-state lifecycle (`RUNNING ↔ IDLE`), bash execution, `spawnflow` CLI commands, and coordination patterns.
- [Command line](cli.md): every `rlm` command available inside an agent's bash shell.

## Guides

- [Streaming & Hooks](streaming.md): `flow.stream(g, until=...)`, active hooks (`Budget`, `MaxDepth`, `WatchWake`, `CadenceWake`), and live steering.
- [Control](control.md): budgets, depth/width limits, timers, forking, and custom host tools.
- [Graph & Storage](node_model.md): `Graph`, `Agent`, `Snapshot`, `Event`, `Usage`, and the content-addressed `ObjectStore`.
- [Observability](observability.md): read-only consumers (`LiveTree`, `TraceLogger`), event replay, and readonly graph inspection.
- [Runners & Sandboxing](runtimes.md): `LocalBashRunner`, `DockerBashRunner`, and implementing custom `BashRunner`s.
- [Security](security.md): trust model, Docker isolation, and host tool boundaries.
- [Prompt Customization](prompt_customization.md): configuring `AgentProfile(system=...)` and `DEFAULT_PROMPT`.
- [Injections & Context Editing](injections.md): `agent.inject()`, `drop()`, `replace()`, and `strip_reasoning()`.
- [Skills](skills.md): loading `SKILL.md` files into agent profiles.

## Examples & Internals

- [Shepherd walkthrough](shepherd.md): zero-copy `fork(at=sha)` branching on Sokoban with zero context replay.
- [Example results](example_results.md): verified v2 runs across needle, peers, review, board, boids, shepherd, and OOLONG.
- [Positioning](positioning.md): how spawnflow compares to other agent frameworks.
- [Internals](internals.md): the scheduler, bridge, event loop, and disk layout.
