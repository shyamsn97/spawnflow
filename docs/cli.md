# Command Line (`rlm`)

Inside every agent's `bash` session, `rlmflow` puts the `rlm` CLI on `PATH` and injects `RLM_URL` and `RLM_AGENT_ID`. All `rlm` commands talk to the local HTTP bridge (`rlmflow/bridge.py`) and mutate or query the live `Graph`.

## Reference

| Command | Description |
| --- | --- |
| `rlm idle` | Transition the current agent to `IDLE` (0 tokens) when finished or waiting on children/peers. |
| `rlm spawn [--profile P] [--name N] [--key K] <task>` | Spawn a child agent. `--key K` makes spawning idempotent per parent. |
| `rlm status` | Print all agents in the graph (`id`, `name`, `profile`, `state`, `workdir`). |
| `rlm send <id\|name> <message>` | Deliver a message to another agent and wake it if `IDLE`. |
| `rlm put <key> [--if-absent] <value>` | Write a value to the shared KV store. A trailing `/` appends a unique key under that prefix. `--if-absent` performs an atomic `O_CREAT \| O_EXCL` claim (exits non-zero if key already exists). |
| `rlm get <key>` | Read a value from the shared KV store. |
| `rlm list [prefix]` | List keys (and authors/timestamps) under `prefix`. |
| `rlm watch <prefix> [--match STR]` | Register an opt-in watch on `prefix` (used with `WatchWake`). |
| `rlm unwatch <prefix>` | Remove a registered watch on `prefix`. |
| `rlm ctx` | Print indexed summary of the current agent's context window. |
| `rlm drop <index>` | Losslessly drop message `<index>` from the active snapshot (original remains in history). |
| `rlm replace <index> <text>` | Losslessly replace message `<index>` text (e.g., to compact a huge tool output). |
| `rlm tools` | List available host Python tools and their signatures. |
| `rlm call <name> [json\|-]` | Invoke a host tool with JSON arguments (or `-` to read JSON from stdin). Built-in: `llm_query`. |

## Example: parallel `llm_query` from Python in bash

```bash
python3 - <<'PY'
import json, subprocess
from concurrent.futures import ThreadPoolExecutor

def classify(chunk: str) -> str:
    payload = json.dumps({"prompt": f"Classify each line:\n{chunk}"})
    p = subprocess.run(["rlm", "call", "llm_query", "-"], input=payload, text=True, capture_output=True, check=True)
    return p.stdout.strip()

with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(classify, chunks))
PY
```
