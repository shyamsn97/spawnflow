# Command Line (`spawnflow`)

Inside every agent's `bash` session, `spawnflow` puts the `spawnflow` CLI on `PATH` and injects `SPAWNFLOW_URL` and `SPAWNFLOW_AGENT_ID`. All `spawnflow` commands talk to the local HTTP bridge (`spawnflow/bridge.py`) and mutate or query the live `Graph`.

## Reference

| Command                                                                                 | Description                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `spawnflow idle`                                                                        | Transition the current agent to `IDLE` (0 tokens) when finished or waiting on children/peers.                                                                                                   |
| `spawnflow spawn [--fork] [--shared-workdir] [--profile P] [--name N] [--key K] <task>` | Spawn a child agent. `--key K` makes spawning idempotent per parent. `--fork` clones the parent's current context zero-copy (and copies the workspace unless `--shared-workdir` is passed).     |
| `spawnflow status`                                                                      | Print all agents in the graph (`id`, `name`, `profile`, `state`, `workdir`).                                                                                                                    |
| `spawnflow send <id\|name> <message>`                                                   | Deliver a message to another agent and wake it if `IDLE`.                                                                                                                                       |
| `spawnflow put <key> [--if-absent] <value>`                                             | Write a value to the shared KV store. A trailing `/` appends a unique key under that prefix. `--if-absent` performs an atomic `O_CREAT \| O_EXCL` claim (exits non-zero if key already exists). |
| `spawnflow get <key>`                                                                   | Read a value from the shared KV store.                                                                                                                                                          |
| `spawnflow list [prefix]`                                                               | List keys (and authors/timestamps) under `prefix`.                                                                                                                                              |
| `spawnflow watch <prefix> [--match STR]`                                                | Register an opt-in watch on `prefix` (used with `WatchWake`).                                                                                                                                   |
| `spawnflow unwatch <prefix>`                                                            | Remove a registered watch on `prefix`.                                                                                                                                                          |
| `spawnflow ctx`                                                                         | Print indexed summary of the current agent's context window.                                                                                                                                    |
| `spawnflow drop <index>`                                                                | Losslessly drop message `<index>` from the active snapshot (original remains in history).                                                                                                       |
| `spawnflow replace <index> <text>`                                                      | Losslessly replace message `<index>` text (e.g., to compact a huge tool output).                                                                                                                |
| `spawnflow tools`                                                                       | List available host Python tools and their signatures.                                                                                                                                          |
| `spawnflow call <name> [json\|-]`                                                       | Invoke a host tool with JSON arguments (or `-` to read JSON from stdin). Built-in: `llm_query`.                                                                                                 |

## Inspecting Saved Graphs (`spawnflow graph`)

`spawnflow graph <dir> <subcommand>` opens a saved `Graph` directory **read-only** (`readonly=True`) — no live server or `SPAWNFLOW_URL` required, and portable across local, Docker, and Modal runners. Every subcommand supports `--json`.

| Command | Description |
| --- | --- |
| `spawnflow graph <dir> tree` | Indented agent tree with state, steps, and token counts |
| `spawnflow graph <dir> agents [--state S] [--top]` | TSV of agents (`id`, `name`, `profile`, `state`, `steps`, `tokens`, `cost`, `parent`) |
| `spawnflow graph <dir> usage [agent]` | Token & USD cost summary (graph totals break out `extra` / `llm_query` when non-zero) |
| `spawnflow graph <dir> kv [prefix] [--full]` | List shared KV entries with resolved author name and 120-char preview (`--full` for untruncated values) |
| `spawnflow graph <dir> get <key>` | Print exact raw value of a KV entry (exit 1 if missing) |
| `spawnflow graph <dir> history <agent> [--last N]` | Node timeline (`#idx`, `sha[:8]`, `op`, `state`, `msgs`, `tree[:8]`, `tokens`, `rel_time`) |
| `spawnflow graph <dir> messages <agent> [--at SHA] [--last N] [--range A:B] [--role R] [--full] [--reasoning]` | Compact transcript view preserving original `[idx]` (`--at` accepts SHA prefixes, `head`, `root`, `head~N`, `<sha>~N`) |
| `spawnflow graph <dir> events [--after SEQ] [--kind K] [--agent A] [--last N]` | Durable event journal with resolved agent names and graph-relative timestamps |
| `spawnflow graph <dir> files <agent> [--at SHA] [-l]` | List workspace snapshot files (with byte sizes under `-l`) |
| `spawnflow graph <dir> file <agent> <path> [--at SHA]` | Print exact file bytes from a snapshot |
| `spawnflow graph <dir> diff <agent> [sha1] [sha2] [--stat] [-- <path>...]` | Unified diff (or `--stat`) between workspace snapshots (defaults to `root..head`) |
| `spawnflow graph <dir> grep <pattern> [--agent A] [--in SOURCES] [-i] [-F] [--max N] [--all-history]` | Regex or `-F` literal scan across `messages`, `kv`, and `files` (default `--max 50`, exit 0 on match / 1 on none) |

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
