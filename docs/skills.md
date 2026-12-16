# Agent Skills (`SKILL.md`)

`spawnflow` supports the [Agent Skills](https://agentskills.io) standard (`SKILL.md` with YAML frontmatter) in both directions:

## 1. Using `spawnflow` from Claude Code / Cursor / Codex

The bundled `spawnflow/skills/spawnflow/SKILL.md` links to the same six
workflow references used by [profile guidance](prompt_customization.md).
Use `spawnflow --help` and `spawnflow <command> --help` for command syntax.

Find the bundled skill path after `pip install spawnflow`:

```bash
spawnflow skill path    # prints the path to the bundled spawnflow skill directory
spawnflow skill show    # prints the full SKILL.md
```

To copy the entry point and references into a native skill directory, choose
`claude`, `cursor` or `codex` explicitly (`all` is the default):

```bash
spawnflow skill install --target claude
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

Only a compact `<available_skills>` catalog (name, frontmatter description and
absolute path) is included in the instructions. Agents read the full file on
demand, so the worker must be able to access the advertised paths. Claude Code
and Codex skip catalog entries for matching files in their standard user or
workspace skill directories. Pass the launch directory to
`profile.preview_prompt("task", workdir=...).skill_catalog` to check the result.
`guidance="none"` does not disable explicitly configured skills.
