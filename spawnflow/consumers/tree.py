"""Live terminal tree consumer (`LiveTree`)."""

from __future__ import annotations

import sys
import time
from contextlib import suppress
from typing import Any

from ..graph import Agent, Event, Graph, NodeState


class LiveTree:
    """Read-only live tree consumer for `flow.stream(g)` / `flow.run(g, consumers=[...])`."""

    def __init__(
        self,
        *,
        title: str = "",
        every_s: float = 0.05,
        spinners: bool = True,
        rich: bool | None = None,
    ) -> None:
        self.title = title
        self.every_s = every_s
        self.spinners = spinners
        self.last_paint = 0.0
        self.live: Any = None
        self.closed = False
        self._graph: Graph | None = None
        self._active_cmd: dict[str, str] = {}
        self.use_rich = _rich_importable() and (
            rich is True or (rich is None and sys.stdout.isatty())
        )

    def __call__(self, event: Event, g: Graph) -> None:
        if self.closed:
            return
        self._graph = g
        if event.kind == "tool_start" and event.agent_id:
            cmd = str(event.data.get("command", "")).strip().splitlines()[0][:60]
            self._active_cmd[event.agent_id] = cmd
        elif event.kind in ("step", "state") and event.agent_id:
            self._active_cmd.pop(event.agent_id, None)

        now = time.monotonic()
        if self.every_s and now - self.last_paint < self.every_s:
            return
        self._paint()

    def close(self) -> None:
        if self.closed:
            return
        self.last_paint = 0.0
        self._paint(final=True)
        if self.live is not None:
            with suppress(Exception):
                self.live.stop()
            self.live = None
        self.closed = True

    def render(self) -> str:
        if self._graph is None:
            return ""
        body = self._graph.format_tree()
        return f"{self.title}\n{body}" if self.title else body

    def _paint(self, *, final: bool = False) -> None:
        self.last_paint = time.monotonic()
        if self._graph is None:
            return
        if not self.use_rich:
            text = self.render()
            if text:
                print(text, flush=True)
            return

        from rich.live import Live
        from rich.panel import Panel

        tree = self._rich_tree(self._graph)
        body: Any = Panel(tree, title=self.title, border_style="dim") if self.title else tree
        if self.live is None:
            self.live = Live(
                body,
                refresh_per_second=12 if self.spinners else 4,
                vertical_overflow="visible",
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self.live.start()
        else:
            self.live.update(body, refresh=True)
        if final:
            self.live.refresh()

    def _rich_tree(self, g: Graph) -> Any:
        from rich.spinner import Spinner
        from rich.text import Text
        from rich.tree import Tree

        def label(a: Agent) -> Any:
            tok = a.usage.total_tokens
            cmd = self._active_cmd.get(a.id, "")
            suffix = f" · $ {cmd}" if cmd else ""
            text = f"{a.name} ({a.profile}) · {a.steps} steps · {tok:,} tok{suffix}"
            if a.state == NodeState.DONE:
                return Text.assemble(("✓ ", "green"), (text, "green"))
            if a.state == NodeState.IDLE:
                return Text.assemble(("⏸ ", "yellow"), (text, "yellow"))
            if self.spinners:
                return Spinner("dots", text=Text(text, style="cyan"))
            return Text.assemble(("• ", "cyan"), (text, "cyan"))

        root = Tree(Text(self.title or g.dir.name, style="bold"), guide_style="dim")

        def populate(branch: Any, a: Agent) -> None:
            for c in a.children():
                sub = branch.add(label(c), guide_style="dim")
                populate(sub, c)

        for top in g.top_level_agents():
            populate(root.add(label(top), guide_style="dim"), top)
        return root


def _rich_importable() -> bool:
    try:
        import rich  # noqa: F401

        return True
    except ImportError:
        return False
