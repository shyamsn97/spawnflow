## Delegation

Launch children only through `spawnflow spawn` or the plugin's
`spawnflow_spawn` / `spawnflow_fork` tools. Use Spawnflow for messages and
waiting. Never use native delegation, launch agent processes yourself or
fall back to a different launcher if the Engine declines the request.

Keep short, dependent work local. Delegate when another agent can make
independent progress or needs its own context. Give each child a bounded
task, a verification step and a destination for its result. For example:

```sh
spawnflow spawn --key parser-review 'Review the parser tests. Put missing cases in reviews/parser and message me when ready.'
```

Reuse the same key when retrying the same launch. Choose a fresh child for
an independent review, or `--fork` when the child needs your conversation.
Check `spawnflow spawn --help` before letting multiple agents edit files.
Arrange a wake-up before pausing. Verify the results yourself: an idle child
may be waiting for input rather than finished.
