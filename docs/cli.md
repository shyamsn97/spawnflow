# Command Line (`spawnflow`)

Managed agents get `spawnflow` on `PATH` with `SPAWNFLOW_URL` and
`SPAWNFLOW_AGENT_ID` set. The Spawnflow Engine handles all live delegation
and orchestration. `spawnflow graph` works offline.

## Interactive Claude Code

Install `spawnflow` on `PATH` so the plugin's hooks and MCP server can
invoke it. From the workspace to track, use a **new graph directory** for
each Claude session. Replace the plugin path with the absolute path to
[`plugins/claude`](../plugins/claude) in your checkout:

```bash
(
  exports=$(spawnflow up /tmp/new-run --default-harness claude) || exit 1
  eval "$exports"
  trap 'spawnflow down' EXIT
  claude --plugin-dir /absolute/path/to/plugins/claude
)
```

`up` pins a controller and exports its environment inside the subshell.
`down` releases the pin and keeps the graph. The plugin captures the first
prompt and subsequent visible activity, including native reads, edits and
Bash results. `/spawnflow:run` is optional.

While the controller environment is present, `PreToolUse` denies native
`Agent`, `Task`, `TeamCreate`, `TeamDelete` and `SendMessage` calls before
execution, even if the server is down.
Denial does not launch a replacement or queue work. Use the plugin's MCP
tools to make explicit requests to the same Engine as the CLI:

- `spawnflow_spawn` starts fresh; `spawnflow_fork` inherits history and
  accepts an optional `at` (`head` or a unique SHA prefix). Both require
  a `task` and a stable `key` and return the child's ID and name. Set
  `harness` to `claude`, `codex` or `pi` (optionally `:model`) to choose
  a worker. Otherwise the pinned controller uses `--default-harness` or
  Claude Code. Launching a worker may incur provider charges.
- `spawnflow_send` takes a `target` (ID or unique name) and a `message`.
- `spawnflow_wait` returns states and last replies for `targets` (default:
  direct children). Set `timeout` to `0` to poll once.

`up` and `run` snapshot workspaces by default, including external directories
and eligible untracked files. Add `--no-snapshot` to either command to
disable snapshots for the run and its children. See [workspace snapshots](node_model.md#workspace-snapshots).

### Claude-to-Bash handoff

From this checkout, with Git, Bash and a signed-in `claude` on `PATH`:

```bash
uv run --frozen python examples/graph/08_claude_plugin.py
```

The [example](../examples/graph/08_claude_plugin.py) runs headless Claude Code
with the local plugin. Claude usage may be billed. Claude calls `spawnflow_spawn`
to launch a local command worker (`git hash-object sample.txt`), then
`spawnflow_wait` to collect its result. After Claude exits and the controller
detaches, the example changes `sample.txt` and reopens the graph.

The Bash fork starts at the **wait result**, before Claude's final answer. It
checks the restored file against the inherited hash and writes `verified.txt`
only in the fork. By default the Bash command is scripted. Pass `--model
gpt-5.4-mini` with the OpenAI extra and credentials to let a second model
choose the commands instead (additional charges and local shell execution).

The example keeps its run directory. Set `RUN` to the path it prints:

```bash
uv run --frozen spawnflow graph "$RUN/graph" tree
uv run --frozen spawnflow graph "$RUN/graph" messages root --full
uv run --frozen spawnflow graph "$RUN/graph" file verify verified.txt
```

To exercise the installed Claude CLI, plugin, Engine and Bash without paid
model calls, run `uv run --frozen pytest -q tests/test_claude_example.py`.
The test supplies model responses on localhost and skips if `claude` is absent.

## Delegating work

Launch every subagent through the Engine: use `spawnflow spawn`, the plugin
MCP tools or [live Engine-bound Python calls](bash-execution-design.md#one-path-for-delegation).
Do not invoke native subagent tools.

```bash
spawnflow spawn --key review --name reviewer "Review the parser tests."
spawnflow send reviewer "Include malformed input cases."
spawnflow wait reviewer --timeout 120
```

By default, a child starts with its own task in the parent's directory.
`--fork` inherits the caller's conversation and uses a separate workspace
unless `--shared-workdir` is set. For a saved point, use
`spawnflow spawn --fork --at "$SHA" --key retry "Try a different fix."`
Live `--at` accepts `head` or a unique SHA prefix in the caller's history.
It requires `--fork` and a saved tree, and excludes `--shared-workdir`.

Reuse a launch key on retries: the same parent gets the original child,
even if the task changed. Choose a new key for a new child. The CLI's
`--key` is optional; both MCP launch tools require it.

## Reference

| Command                                                                                 | Description                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `spawnflow idle` / `spawnflow done` | Pause a managed agent after the turn, or finish permanently. |
| `spawnflow spawn [--fork [--at SHA]] [--shared-workdir] [--profile P] [--harness H] [--name N] [--key K] <task>` | Launch a child or fork through the Engine and print its ID and name. |
| `spawnflow wait [id\|name ...] [--all] [--timeout SECONDS]` | Wait for agents to become `IDLE` or `DONE`. |
| `spawnflow exec [--no-snapshot] <command>` | Validate the live attachment and working directory, then run Bash locally and record the result. |
| `spawnflow status`                                                                      | Print all agents in the graph (`id`, `name`, `profile`, `state`, `workdir`).                                                                                                                    |
| `spawnflow send <id\|name> <message>`                                                   | Deliver a message to another agent and wake it if `IDLE`.                                                                                                                                       |
| `spawnflow put <key> [--if-absent] [text]` | Write shared text from arguments or stdin and print the key. A trailing `/` appends a unique key. `--if-absent` claims a key atomically (exit 1 if taken). |
| `spawnflow get <key>` | Print the text at one exact key. |
| `spawnflow list [prefix]` | Show keys, authors and previews. Marks the prefix seen for the caller. |
| `spawnflow watch <prefix> [--match STR]`                                                | Register an opt-in watch on `prefix` (used with `WatchWake`).                                                                                                                                   |
| `spawnflow unwatch <prefix>`                                                            | Remove a registered watch on `prefix`.                                                                                                                                                          |
| `spawnflow ctx`                                                                         | Print indexed summary of the current agent's context window.                                                                                                                                    |
| `spawnflow drop <index>`                                                                | Losslessly drop message `<index>` from the active snapshot (original remains in history).                                                                                                       |
| `spawnflow replace <index> <text>`                                                      | Losslessly replace message `<index>` text (e.g., to compact a huge tool output).                                                                                                                |
| `spawnflow tools`                                                                       | List available host Python tools and their signatures.                                                                                                                                          |
| `spawnflow call <name> [json\|-]`                                                       | Invoke a host tool with JSON arguments (or `-` to read JSON from stdin). Built-in: `llm_query`.                                                                                                 |

## Sharing text in a live graph

Use stdin for multiline text. These example keys are chosen by the application:

```bash
spawnflow put solutions/t01 < solution.py
spawnflow put scores/t01 "0.81"
spawnflow list scores/
spawnflow get solutions/t01
```

`get` prints a newline after the value. For exact text, use Python's
[`g.get(key)`](node_model.md#shared-text). To inspect the same keys after
the run, use `spawnflow graph runs/main kv scores/` and
`spawnflow graph runs/main get solutions/t01`.

## Inspecting Saved Graphs (`spawnflow graph`)

The inspection commands below open a saved graph **read-only** — no live server or `SPAWNFLOW_URL` required. Every subcommand supports `--json`. For `files` and `file`, an explicit `--at` requires a saved tree, even for `head`.

| Command | Description |
| --- | --- |
| `spawnflow graph <dir> tree` | Indented agent tree with state, steps, and token counts |
| `spawnflow graph <dir> agents [--state S] [--top]` | TSV of agents (`id`, `name`, `profile`, `state`, `steps`, `tokens`, `cost`, `parent`) |
| `spawnflow graph <dir> usage [agent]` | Token & USD cost summary (graph totals break out `extra` / `llm_query` when non-zero) |
| `spawnflow graph <dir> kv [prefix] [--full]` | List shared KV entries with resolved author name and 120-char preview (`--full` for untruncated values) |
| `spawnflow graph <dir> get <key>` | Print the full text, adding a final newline if absent (exit 1 if missing). `--json` preserves the original string in `value`. |
| `spawnflow graph <dir> history <agent> [--last N]` | Node timeline (`#idx`, `sha[:8]`, `op`, `state`, `msgs`, `tree[:8]`, `tokens`, `rel_time`) |
| `spawnflow graph <dir> messages <agent> [--at SHA] [--last N] [--range A:B] [--role R] [--full] [--reasoning]` | Compact transcript view preserving original `[idx]` (`--at` accepts SHA prefixes, `head`, `root`, `head~N`, `<sha>~N`) |
| `spawnflow graph <dir> events [--after SEQ] [--kind K] [--agent A] [--last N]` | Durable event journal with resolved agent names and graph-relative timestamps |
| `spawnflow graph <dir> files <agent> [--at SHA] [-l]` | List workspace snapshot files (with byte sizes under `-l`) |
| `spawnflow graph <dir> file <agent> <path> [--at SHA]` | Print exact file bytes from a snapshot |
| `spawnflow graph <dir> diff <agent> [sha1] [sha2] [--stat] [-- <path>...]` | Unified diff (or `--stat`) between workspace snapshots (defaults to `root..head`) |
| `spawnflow graph <dir> grep <pattern> [--agent A] [--in SOURCES] [-i] [-F] [--max N] [--all-history]` | Regex or `-F` literal scan across `messages`, `kv`, and `files` (default `--max 50`, exit 0 on match / 1 on none) |

## Recording completed work offline

With the Engine detached, `append` reads an existing result from stdin,
calls `Agent.append()` and prints the node SHA. It never executes the
command or tool. Use `--source-id` for a retryable observation and
`--no-snapshot` to skip file capture for this step.

```bash
printf '2 failed\n' | spawnflow graph runs/main append alice \
  --command 'pytest -q' --exit-code 1 --source-id test-1
printf 'broken' | spawnflow graph runs/main append alice \
  --tool Read --input '{"file_path":"state"}' --call-id r1
```

## Branching offline

Stop the Engine's ownership of the graph and any processes writing to its
workdirs first. `checkpoint` saves the team; `fork` restores it to a new
directory. Neither command runs agents.

```bash
spawnflow graph runs/main workspaces
sha=$(spawnflow graph runs/main checkpoint)
spawnflow graph runs/main checkpoints --json
spawnflow graph runs/main checkpoint show "$sha" --json
spawnflow graph runs/main fork --at "$sha" --into runs/alternative
```

`workspaces` groups agents by resolved directory. The text view shows `mixed`
when agent heads disagree; it does not snapshot live files. `checkpoints`
and `checkpoint show` are also read-only. `show` and `fork` accept unique SHA
prefixes. Add `--include-external DIR` to `checkpoint` for each workspace
outside the graph's managed workdirs. The fork restores these inside its own
graph, never over the external directory.

To branch just **one agent** inside the original graph instead, use a **node**
selector. This prepares an agent with a separate workspace and live shared
KV. It does not launch a model:

```bash
spawnflow graph runs/main fork-agent alice --at head~2 --name retry --json
```

See [Graph checkpoints and workspace forks](graph-fork-design.md) for the Python API and snapshot limits.

## Example: parallel `llm_query` from Python in bash

These are one-shot Engine tool calls, not subagents. Use `spawnflow spawn`
for work that needs an agent's own history and lifecycle.

```bash
python3 - <<'PY'
import json, subprocess
from concurrent.futures import ThreadPoolExecutor

chunks = ["Great service", "Poor delivery"]

def classify(chunk: str) -> str:
    payload = json.dumps({"prompt": f"Classify each line:\n{chunk}"})
    p = subprocess.run(["spawnflow", "call", "llm_query", "-"], input=payload, text=True, capture_output=True, check=True)
    return p.stdout.strip()

with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(classify, chunks))
PY
```
