# Skills

To give an agent domain instructions from a `SKILL.md` file (or any markdown prompt file), append it to `DEFAULT_PROMPT` on an `AgentProfile`:

```python
from pathlib import Path
from spawnflow import AgentProfile, DEFAULT_PROMPT, Flow

skill = Path("skills/triage/SKILL.md").read_text(encoding="utf-8")

flow = Flow(
    profiles={
        "triage": AgentProfile(
            model="gpt-5.4-mini",
            system=f"{DEFAULT_PROMPT}\n\n{skill}",
        )
    }
)
```

Because `AgentProfile.system` is plain text, skills compose cleanly with version control and require no framework-specific loader.
