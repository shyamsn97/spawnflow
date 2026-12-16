# Explicit, portable guidance for spawnflow agents

**Status: implemented.** For usage and migration examples, see
[Prompt customization](prompt_customization.md) and [Skills](skills.md).

**Use `spawnflow --help` to discover commands and `spawnflow <command> --help`
to learn how to use one.** This is the same interface for people and agents
on every shell-capable harness. No separate guide command or skill installation
should be required to use the CLI.

An agent fixing a CSS bug needs to know how to finish its turn. It shouldn't
have to read advice about parallel classification. An agent doing classification
should be able to find that advice whether it runs under Bash, Claude Code,
Codex or a custom harness.

**Default to a short protocol. Make the rest discoverable. Let the caller
choose exactly what goes into context.** Selecting guidance changes what the
agent reads, never what it can do.

## Profile API

```python
from spawnflow import AgentProfile, ShellHarness

# Omitted guidance means "minimal", equivalent to ["protocol"].
worker = AgentProfile(model="gpt-5.4-mini")

# Teach this agent how to coordinate, without the other playbooks.
lead = AgentProfile(
    harness=ShellHarness.claude(),
    system="Own the review. Synthesize findings into one report.",
    guidance=["protocol", "delegation", "coordination"],
    skills=["./skills/code-review"],
)

# The host already explains the lifecycle. Include just one topic.
classifier = AgentProfile(model="gpt-5.4-mini", guidance=["map-reduce"])

# Compare an external harness with and without bundled guidance.
baseline = AgentProfile(harness=ShellHarness.codex(), guidance="none")
instructed = AgentProfile(harness=ShellHarness.codex(), guidance="full")
```

- `"minimal"` (default) selects only `protocol`. No `"auto"`: the harness
  determines how to deliver the selection, not which topics to choose.
- A list selects **exactly** those sections, in caller order. No implicit
  protocol, dependencies or topic catalog. Keep the first occurrence of each
  name. Reject unknown names before launch and show the valid choices.
- `"none"` or `[]` selects nothing. A fresh external session with no `system`
  or `skills` gets the task unchanged. The CLI and graph environment still work.
- `"full"` selects every bundled **in-graph** section in the order below.
  It does not inline user skills, host setup instructions or every CLI flag.
  Pin a list if new topics should not be picked up on upgrade.

Keep three inputs independent. `system` is the caller's instruction, `guidance`
is bundled text to include up front, and `skills` points to optional material
to read on demand. `guidance="none"` doesn't erase explicitly requested skills,
change `require_bash`, disable hooks or suppress real messages. It also can't
remove instructions an external harness loads from its own environment.

## What belongs where

### 1. A short protocol

The default `protocol` section points to CLI help and distinguishes pausing
with `spawnflow idle` from finishing permanently with `spawnflow done`.
Inspect the exact text with `AgentProfile(require_bash=False).system_prompt()`.

The distinction between waiting and finishing matters even if the agent never
opens a skill. Keep the bash tool contract local to `BashHarness` and consistent
with `require_bash`. Never tell an external coding agent that bash is its only
tool. Enforce lifecycle rules and limits in the runtime, not through prose.

### 2. `--help` is the CLI reference

An agent that wants to delegate work and avoid duplicate claims should be
able to learn everything it needs from the installed CLI:

```bash
spawnflow --help          # What can I do?
spawnflow spawn --help    # How do I start a child or fork my context?
spawnflow put --help      # How do I claim work only if it's unclaimed?
```

Keep the reference at the command definition, where the syntax already lives:

- **Top-level help:** give each command a one-line purpose and point to
  `spawnflow <command> --help` for details.
- **Command help:** explain arguments, defaults and side effects. Include a
  short runnable example and describe the result. For `spawn`, explain how
  `--key` affects retries and what `--fork` shares. For `put`, explain how
  to tell whether `--if-absent` won the claim.
- **Live discovery:** `spawnflow tools` lists the host tools registered for
  this run. `spawnflow call --help` explains how to invoke one.

Keep `-h` and `--help` available offline, without starting an Engine, making
a model call or changing a graph. Don't copy the flag reference into prompts
or skills.

### 3. One skill with reusable workflow guides

Start with the bundled `spawnflow` skill. Keep `SKILL.md` as the entry point
for someone running spawnflow from outside a graph. Link to small Markdown
files under `spawnflow/skills/spawnflow/references/` for agents already inside
one. Use the same files for inline guidance and native skills. Skills explain
when and why to combine commands; `--help` explains how each command works.

1. `protocol` — the short lifecycle and discovery text above.
2. `delegation` — when to spawn, fork or keep work local; what to ask a child to return.
3. `coordination` — messaging, shared KV, atomic claims, watches and waiting.
4. `context` — inspecting and pruning history, snapshots and branching.
5. `map-reduce` — when to batch one-shot `llm_query` calls instead of spawning agents.
6. `research` — comparing experiments and preserving lineage and results.

Make each file useful on its own. For example, `coordination` should explain
why checking a key and then writing it can give two workers the same task,
and show how `put --if-absent` avoids that race. Leave the complete flag list
to `spawnflow put --help`.

For optional deeper reading, the existing `spawnflow skill show` prints the
entry point and `spawnflow skill path` locates the bundled directory.
`spawnflow skill install` copies the references with `SKILL.md`. The repository
entry point links to the package copy. Split out independent skills only when
they need their own discovery triggers.

## Delivery and inspection

Resolve the selection once when configuring a profile. Pass caller instructions,
selected guidance and optional skill metadata separately through the existing
turn configuration. The Engine transports them; it doesn't interpret prompts.
Use the same defaults for SDK profiles and agents started from a CLI harness spec.

- **Bash:** send its tool instructions, selected guidance, caller instructions
  and any requested skill catalog in the system channel. Never inline skill bodies.
- **Claude Code:** use `--append-system-prompt` to preserve the harness's own
  system instructions. Both Claude Code and Codex use native discovery for
  matching files in known skill roots. Installing a skill is always explicit.
- **Codex, generic shell and ACP:** without an additive system flag, show the selected
  text as a clearly labeled prefix on a fresh session. Omit the prefix entirely
  when there's nothing to add. Standard CLI help works without a skill loader.
- **Custom harnesses:** `TurnContext.system` is the literal caller text,
  `guidance` maps section names to text in order, and `skills` is a tuple of
  skill metadata. The harness chooses the delivery channel.

Use actual session lifetime, not graph turn number. A resumed session that
retains instructions needs only new mail. A stateless CLI or a new ACP session
needs the selected instructions again. A fork may inherit its parent's context;
`"none"` prevents new additions, not historical ones. Use a fresh session for
a clean baseline.

`profile.preview_prompt(task="Review this diff")` uses the same renderer as a
fresh launch. It returns `sections`, `instructions`, `channel`, `skill_catalog`
and `prompt`. It cannot see the private prompt of an external CLI or predict
what a custom harness will do. Preview never calls `agent.inject()`, writes
graph history or wakes an agent.

## What gets simpler

Previously the SDK flattened the bash default, user text and skill catalog.
External harnesses recovered the user suffix by matching English sentences.
Editing the advice could silently drop unrelated user instructions.

Now the inputs stay separate through the worker boundary. A single renderer
composes them for delivery. Pending-message collection never parses prompt
text. Protocol v2 prevents older workers from silently restoring the preamble
on a `guidance="none"` run. Upgrade the Engine and workers together.

This simplifies the prompt path, not necessarily the total line count.
Packaging and preview add code. The payoff is that editing a skill can't
change how a harness handles user instructions.

## Migration and acceptance checks

1. Test `spawnflow --help`, `spawnflow spawn --help` and `spawnflow put --help`
   offline from the installed wheel. Check that key flags have explanations
   and examples, not just names. Verify installed skill references match the
   corresponding inline sections.
2. Test selection and preview with defaults, exact lists, duplicates,
   unknown names, empty selections and `"full"`. Verify `system` and `skills`
   work independently of the selection.
3. Migrate `DEFAULT_PROMPT + extra` callers to `system=extra` plus an explicit
   selection. The deprecated `DEFAULT_PROMPT` export is now an empty string.
   Use `guidance="none"` if your custom prompt already supplies all guidance.
4. Use fake clients and CLIs to compare preview with actual delivery. Cover
   fresh, resumed, forked and stateless sessions, including a custom system
   string containing the old sentinel phrases. Verify the external baseline
   gets the original task and can still invoke the CLI.
5. Compare minimal and full guidance on a single-agent task, a coordinating
   pair and a batch extraction task. Check completion, correct waiting and
   results alongside prompt size. Smaller prompts alone aren't evidence that
   agents can discover the API.
