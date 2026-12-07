# Prompt Customization

Each profile in `Flow(profiles={...})` is an `AgentProfile`:

```python
from spawnflow import AgentProfile, DEFAULT_PROMPT, Flow

reviewer_prompt = (
    DEFAULT_PROMPT
    + "\nYou are a strict code reviewer. Focus on correctness, edge cases, and tests."
)

flow = Flow(
    profiles={
        "coder": AgentProfile(model="gpt-5.4-mini"),
        "reviewer": AgentProfile(model="gpt-5.4", system=reviewer_prompt),
    }
)
```

- If `system` is omitted, `AgentProfile` uses `DEFAULT_PROMPT` (which documents the `bash` tool, `spawnflow` CLI commands, and built-in `llm_query`).
- You can also set per-profile `reasoning_effort`, `timeout`, or a custom `client` (`LLMClient`).
