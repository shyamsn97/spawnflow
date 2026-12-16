## Map-reduce

Use deterministic code for exact transformations. When many independent
records need semantic judgment, batch them into bounded chunks and use
`spawnflow llm_query` instead of starting a multi-turn agent for each item.
Try one representative chunk first:

```sh
spawnflow llm_query 'Return one JSON object per record with its id and topic.' < chunk.txt
```

Keep stable input IDs, limit concurrent calls to the available budget and
validate the returned IDs and schema before merging. Retry only missing or
invalid batches. Use a child agent instead when the work needs tools or
multiple rounds of investigation.
