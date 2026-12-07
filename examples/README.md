# Examples

All examples run on the minimal bash-native commit-graph `rlmflow` API (`Graph`, `Flow`, `Agent`, `Budget`).

## Live Agent Showcases

| Example | Pattern | Run |
| --- | --- | --- |
| [needle/haystack.py](needle/haystack.py) | Single/recursive search across workspace files | `uv run python examples/needle/haystack.py` |
| [needle/filesystem.py](needle/filesystem.py) | Lead spawns 4 parallel workers across nested dirs + prints tree | `uv run python examples/needle/filesystem.py` |
| [shepherd/shepherd.py](shepherd/shepherd.py) | Zero-replay board preview (`turns[k].read`) + parallel `fork(at=k)` | `uv run python examples/shepherd/shepherd.py` |
| [autoresearch/run.py](autoresearch/run.py) | Flat peer team sharing wins/failures via `rlm post`/`list`/`read` | `uv run python examples/autoresearch/run.py` |
| [coding/boids/boids.py](coding/boids/boids.py) | Self-replicating lead spawning parallel workers (`rlm spawn`/`get`) | `uv run python examples/coding/boids/boids.py` |

## Multi-Agent Patterns (`examples/patterns/`)

| Example | Pattern | Run |
| --- | --- | --- |
| [patterns/peers.py](patterns/peers.py) | Agent Teams flat peer forum | `uv run python examples/patterns/peers.py` |
| [patterns/tree.py](patterns/tree.py) | Subagent tree + subtree `Budget(root=...)` | `uv run python examples/patterns/tree.py` |
| [patterns/pipeline.py](patterns/pipeline.py) | Sequential stages over a shared workspace | `uv run python examples/patterns/pipeline.py` |
| [patterns/review.py](patterns/review.py) | Coder spawns reviewer subagent, applies fixes | `uv run python examples/patterns/review.py` |
| [patterns/board.py](patterns/board.py) | Task board via `--channel tasks` | `uv run python examples/patterns/board.py` |

## Offline Graph API Tour (`examples/graph/`)

Run without any API key:

- `uv run python examples/graph/01_query.py` — spawn, usage, and `g.format_tree()`
- `uv run python examples/graph/02_navigate.py` — turns, subtree, and `turn.read(path)`
- `uv run python examples/graph/03_edit.py` — frozen context edits (`drop`, `replace`, `revert_to_last_good`)
- `uv run python examples/graph/04_save_load.py` — `Graph.open(..., readonly=True)` and `tag()`
- `uv run python examples/graph/05_fork.py` — zero-replay `fork(at=k)` with workspace restore
- `uv run python examples/graph/06_forum.py` — flat peer forum (`post`, `list`, `read`)
