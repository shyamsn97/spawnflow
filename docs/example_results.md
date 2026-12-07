# Example Results

Verified runs on the v2 bash-native graph runtime:

| Example                                                                                                             | Pattern                                                | Model          | Result                                 | Wall time |
| ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | -------------- | -------------------------------------- | --------- |
| [`examples/needle/filesystem.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/needle/filesystem.py)   | Lead spawns 10 `searcher` children across 100 files    | `gpt-5.4-mini` | Exact match (`3160530`)                | 11.3s     |
| [`examples/patterns/peers.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/patterns/peers.py)         | 3 decentralized peers (`spawnflow send`)               | `gpt-5.4-mini` | Exact sum (`6`)                        | 12.0s     |
| [`examples/patterns/review.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/patterns/review.py)       | Author + reviewer alternating (`spawnflow send`)       | `gpt-5.4-mini` | 2 critique/revise rounds passed        | 20.1s     |
| [`examples/patterns/board.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/patterns/board.py)         | 3 workers claiming tasks (`spawnflow put --if-absent`) | `gpt-5.4-mini` | 3/3 tasks claimed & solved             | 12.1s     |
| [`examples/coding/boids/boids.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/coding/boids/boids.py) | 3 peers, no manager, shared KV + Chrome check          | `gpt-5.4-mini` | 5/5 browser validation checks PASS     | 40.1s     |
| [`examples/shepherd/shepherd.py`](https://github.com/shyamsn97/spawnflow/blob/main/examples/shepherd/shepherd.py)   | 8 zero-copy Sokoban forks (`agent.fork(at=sha)`)       | `gpt-5.4-mini` | 5/8 branches solved (winner: 9 pushes) | 91.5s     |

## OOLONG 128K (`trec_coarse`, 5-task slice, `gpt-5.4`, `max_depth=1`)

Head-to-head against `official-rlm` (`alexzhang13/rlm`) on the first 5 seeded OOLONG 128K tasks:

- **`spawnflow` (built-in `llm_query`)**: mean score **0.200** (1/5 exact; on the two 3,182-row count tasks, predicted `511` vs `571` and `832` vs `748`).
- **`official-rlm`**: mean score **0.236** (1/5 exact + 0.178 partial credit on `754` vs `748`; predicted `77` vs `571` on the other count task).
