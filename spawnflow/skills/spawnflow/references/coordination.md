## Coordination

Use `spawnflow status` to find peers and `send` for direct handoffs. Share
text with `spawnflow put notes/ < report.md` (prints a new key). Browse with
`spawnflow list notes/` and read the full text with `spawnflow get KEY`.
An exact key is overwritten by default. Agent forks share these keys.

Don't check then claim: two workers could both see an empty key. Use:

```sh
spawnflow put claims/parser --if-absent "$SPAWNFLOW_AGENT_ID"
```

Proceed only on success. An "already exists" error means the claim was taken;
check other errors before retrying. Keep claims separate from results so a
claim is never mistaken for completion.

When the run enables watch wakes, watch the result prefix before checking
for existing results. Otherwise ask the producer to send you a message.
Use `spawnflow idle` while waiting; don't block a worker polling in a loop.
