# Prompt Customization

Choose what an agent sees before starting a run. `system` is your own
instruction, `guidance` selects bundled sections to include up front, and
[`skills`](skills.md) advertises optional material to read on demand.

```python
from spawnflow import AgentProfile, ShellHarness

reviewer = AgentProfile(
    harness=ShellHarness.codex(),
    system="Review for correctness, edge cases and missing tests.",
    guidance=["protocol", "coordination"],
)
preview = reviewer.preview_prompt(task="Review the parser.")
print(preview.sections, preview.channel)
print(preview.instructions)  # spawnflow's instruction block, including any skill catalog
print(preview.prompt)        # task as passed to the harness, including any prefix
```

- `"minimal"` (default) includes only `protocol`: CLI discovery via
  `spawnflow --help` and `spawnflow <command> --help`, and when to idle or finish.
- `"none"` or `[]` adds no bundled guidance. With no `system` or `skills`, a
  fresh external session receives just the task.
- `"full"` includes `protocol`, `delegation`, `coordination`, `context`,
  `map-reduce` and `research`, in that order.
- A list selects exactly those sections in order, ignoring duplicates.
  Include `protocol` explicitly if you want it. Unknown names fail at profile creation.

## Delegation is not a prompt setting

The `delegation` section explains how to launch children. Omitting it, even
with `guidance="none"`, does not enable native subagents. All delegation
and orchestration must go through the Spawnflow Engine. For example, a
custom instruction can say:

> Run local tests with your usual tools. For an independent review, use
> `spawnflow spawn --key review "Review the parser"` and reuse that key on
> retries. Use `--fork` to share context or `--fork --at SHA` to branch from
> a saved node.

The [Claude plugin](cli.md#interactive-claude-code) also exposes
`spawnflow_spawn`, `spawnflow_fork`, `spawnflow_send` and `spawnflow_wait`.
Its `PreToolUse` hook denies `Agent` and `Task`; it never converts a denial
into a launch. A skill or prompt alone does not install hooks or capture
tool results. See [host controls and limits](bash-execution-design.md#what-the-host-controls).

## Prompt delivery

Preview is local and doesn't launch a model. Pass `workdir=` to match the
agent's workspace for native skill discovery. Bash uses the system channel
and keeps its tool-call requirement unless `require_bash=False`. Claude Code
uses `--append-system-prompt`. Codex, Pi, generic shell and ACP use a labeled
task prefix when there's content to add. A same-agent resume can retain
previous instructions. A fork starts a fresh session with the selected
graph history and the destination profile's instructions. Custom harnesses
receive `ctx.system`, `ctx.guidance` and `ctx.skills` separately and control
their own delivery.

**Migration:** replace `system=DEFAULT_PROMPT + extra` with `system=extra`.
`DEFAULT_PROMPT` is deprecated and now an empty string. Custom instructions
no longer disable bundled guidance; use `guidance="none"` for that. Upgrade
the Engine and workers together (turn protocol v2). See the
[design and delivery details](guidance-design.md).
