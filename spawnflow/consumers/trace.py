"""JSONL / text stream trace consumer (`TraceLogger`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TextIO

from ..graph import Event, Graph


class TraceLogger:
    """Read-only consumer that logs every `Event` to a stream or JSONL file."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        stream: TextIO | None = None,
        include_ephemeral: bool = False,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.stream = stream
        self.include_ephemeral = include_ephemeral
        self._fp: TextIO | None = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.path.open("a", encoding="utf-8")

    def __call__(self, event: Event, g: Graph) -> None:
        if event.ephemeral and not self.include_ephemeral:
            return
        if self._fp is not None:
            self._fp.write(json.dumps(event.as_dict(), sort_keys=True) + "\n")
            self._fp.flush()
        if self.stream is not None:
            who = g.agent(event.agent_id).name if event.agent_id else "host"
            self.stream.write(f"[{event.seq}] {event.kind:8s} {who} {event.data}\n")
            self.stream.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None
