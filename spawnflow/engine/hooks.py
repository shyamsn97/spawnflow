"""Run-scoped policies. Only explicitly supported hook configurations cross the wire."""

from __future__ import annotations

import asyncio
import inspect
import time
from types import SimpleNamespace

from ..graph import Agent, NodeState
from ..hooks import BUILTINS, Stop, WatchWake
from .events import wire


class Policies:
    """The narrow context used by built-in hooks, independent of client Flow objects."""

    def __init__(self, run, specs):
        self.run = run
        self.started = time.monotonic()
        self.timers = set()
        self.profiles = {
            name: SimpleNamespace(model=p.get("model"), harness=True if p.get("external") else None)
            for name, p in run.profiles.items()
        }
        self.hooks = [self.load(spec) for spec in specs]
        if not any(isinstance(h, WatchWake) for h in self.hooks):
            self.hooks.append(WatchWake())

    @staticmethod
    def load(spec):
        if "callback" in spec:
            return spec
        return BUILTINS[spec["type"]](**spec["config"])

    def update(self, index, spec):
        if spec is None:
            self.hooks[index] = None
        elif index == len(self.hooks):
            hook = self.load(spec)
            self.hooks.append(hook)
            self.run.defer(lambda: self.invoke("start", self.run.graph, only=hook))
        else:
            raise ValueError("invalid hook index")

    def graph_for(self, event):
        return self.run.graph

    def elapsed(self, graph):
        return time.monotonic() - self.started

    @property
    def in_flight_turns(self) -> set[str]:
        # _prepare runs serially. Only assignments past before_step have a
        # pending marker; commit and cancellation both release the lease.
        return {aid for aid, lease in self.run.active.items() if lease.marker is not None}

    def has_hook(self, graph, hook):
        return hook in self.hooks and not self.run.closed

    def call_later(self, graph, delay, fn):
        def fire():
            self.timers.discard(handle)
            if not self.run.closed:
                self.run.defer(fn)

        handle = asyncio.get_running_loop().call_later(delay, fire)
        self.timers.add(handle)

    async def stop(self, graph, agent, *, reason, subtree):
        self.run.stop(agent, reason, subtree)

    async def llm_query(self, prompt, **kwargs):
        caller = kwargs.pop("agent", None)
        if isinstance(caller, Agent):
            caller = caller.id
        elif caller is not None:
            caller = str(caller)
        return await self.run.tool("llm_query", {"prompt": prompt, **kwargs}, caller)

    async def invoke(self, method, *args, only=None):
        for hook in (only,) if only is not None else tuple(self.hooks):
            if isinstance(hook, dict):
                if method != "start" and method not in hook["methods"]:
                    continue
                body = {}
                if method == "after_event":
                    body["event"] = wire(args[0])
                elif method.startswith("before_"):
                    body.update(agent=args[0].id, args=args[1:])
                result = await self.run.session.ask(
                    "hook", index=hook["callback"], method=method, **body
                )
                if isinstance(result, dict) and "stop" in result:
                    result = Stop(result["stop"])
            elif (fn := getattr(hook, method, None)) is not None:
                result = fn(self, *args)
                if inspect.isawaitable(result):
                    result = await result
            else:
                continue
            if method == "before_launch" and result is not None:
                return str(result)
            if method == "before_step":
                agent = args[0]
                if isinstance(result, Stop):
                    if agent.state == NodeState.RUNNING:
                        agent.set_idle(reason=result.reason)
                    return
                if isinstance(result, str) and result:
                    agent.inject(result, reason="hook")

    def close(self):
        for timer in self.timers:
            timer.cancel()
        self.timers.clear()
