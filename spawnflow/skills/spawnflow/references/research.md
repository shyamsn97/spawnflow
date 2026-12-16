## Research

Establish a reproducible baseline and agree on the evaluation metric and
budget before branching. Give each trial a unique ID. Record its parent
trial, hypothesis, changed files, evaluation command, result and artifact
paths together so another agent can reproduce it.

Use the task's existing trial keys and grader. For example, if scores are
under `scores/`, use `spawnflow list scores/` then `spawnflow get solutions/t01`
to inspect the matching source, not a peer's latest edit. If recording trials
yourself, save the tested text under the same ID before publishing the score.
Keep large or binary artifacts in files; sharing a path doesn't copy the file.

Isolate competing edits. Compare trials on the same inputs and report failed
or incomplete trials separately. Recheck a promising result against the
baseline before promoting it. Preserve the original measurements, not just
the current winner.
