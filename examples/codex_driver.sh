#!/usr/bin/env bash
# Drive spawnflow from Codex CLI (`codex exec`).
# Codex reads the bundled spawnflow SKILL.md, writes a small spawnflow script
# to parallelize the task across spawned/forked agents or llm_query, and runs it.
#
# Usage:
#   ./examples/codex_driver.sh "Audit all Python files in spawnflow/ for edge cases and write AUDIT.md"
set -euo pipefail

TASK="${1:-Find every TODO or FIXME across this repo in parallel using worker agents and write a summary to TODO_REPORT.md}"
SKILL_FILE="$(uv run spawnflow skill path)/SKILL.md"

codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
Read ${SKILL_FILE} first to learn the spawnflow Python API and CLI.

Then solve this task by writing and running a small Python script using \`spawnflow\`
(with \`Graph\`, \`Flow\`, \`AgentProfile\`, \`Budget\`, \`MaxDepth(1)\`, and \`LiveTree()\`)
so work is parallelized across spawned/forked agents or \`llm_query\`:

Task: ${TASK}

Use \`gpt-5.4-mini\` for the spawnflow agents, run the script with \`uv run python\`,
verify the output, and print the final result and \`g.format_tree()\`.
"
