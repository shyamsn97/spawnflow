# Agent Skills (`SKILL.md`)

`spawnflow` supports the [Agent Skills](https://agentskills.io) standard (`SKILL.md` with YAML frontmatter) in both directions:

## 1. Using `spawnflow` from Claude Code / Cursor / Codex

`spawnflow` ships its own `SKILL.md` at `skills/spawnflow/SKILL.md` in the repository and bundled inside the Python package.

Find the bundled skill path after `pip install spawnflow`:

```bash
spawnflow skill path    # prints the path to the bundled spawnflow skill directory
spawnflow skill show    # prints the full SKILL.md
```

Link it into Claude Code (or Cursor):

```bash
mkdir -p ~/.claude/skills
ln -s "$(spawnflow skill path)" ~/.claude/skills/spawnflow
```

## 2. Giving skills to `spawnflow` agents (`AgentProfile(skills=...)`)

Pass `skills=[...]` on any `AgentProfile` — accepting individual `SKILL.md` files, single skill directories (`dir/SKILL.md`), or parent skill directories (auto-discovers `*/SKILL.md`):

```python
from spawnflow import AgentProfile, Flow

flow = Flow(
    profiles={
        "coder": AgentProfile(
            model="gpt-5.4-mini",
            skills=[".claude/skills", "skills/triage/SKILL.md"],
        )
    }
)
```

`spawnflow` uses **progressive disclosure**: only a compact `<available_skills>` catalog (`name`, `description`, absolute path) is appended to the system prompt, costing zero tokens for unused skill bodies. When a skill is relevant, the agent reads its full `SKILL.md` (and runs any sibling scripts) via `bash`.
