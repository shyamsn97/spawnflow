---
description: Work on a task in the current pinned Spawnflow graph with native tool capture.
disable-model-invocation: true
---

Verify `spawnflow status` works before starting. If it fails, ask the user to
launch Claude Code with a pinned `spawnflow up` environment. Do not print
environment variables. The plugin captures this session's visible prompts,
local tool inputs, results and final replies from the first prompt onward.
Use local tools directly; don't wrap Bash in `spawnflow exec`.

All delegation and coordination must go through Spawnflow. Use
`spawnflow_spawn` for fresh tasks and `spawnflow_fork` to branch from
history. Supply a task and stable key; reuse the key only for a retry.
Use `spawnflow_send` and `spawnflow_wait` for messages and results.
The equivalent CLI commands are `spawnflow spawn [--fork] --key KEY`,
`spawnflow send` and `spawnflow wait`. Never use Agent, Task, native teams
or direct agent CLIs. If a launch is denied, stop and report the reason.
Do not run `down` until the host exits.

Task: $ARGUMENTS
