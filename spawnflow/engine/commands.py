"""Agent commands against the owning run; independent of the HTTP adapter."""

from secrets import compare_digest

from ..graph import NodeState
from . import execution, turns


def query(owner, action, caller, params):
    g = owner.graph
    run = owner.run
    if action == "health":
        return dict(
            ok=True,
            agents=len(g.agents()),
            running=len(g.agents(state=NodeState.RUNNING)),
            leases=len(run.active) if run else 0,
        )
    if action == "status":
        replies = params.get("messages") == "1"
        return {
            "agents": [
                dict(
                    id=a.id,
                    name=a.name,
                    profile=a.profile,
                    state=a.state,
                    parent_id=a.parent_id,
                    workdir=str(a.workdir),
                    **(
                        {"last_message": a.last_message}
                        if replies and a.state != NodeState.RUNNING
                        else {}
                    ),
                )
                for a in g.agents()
            ],
            "error": run.error if run else None,
        }
    if action == "get":
        entry = g.get_entry(params["key"])
        if entry is None:
            raise KeyError(params["key"])
        return entry
    if action == "list":
        return {"entries": g.list(params.get("prefix", ""), reader=caller)}
    if action == "tools":
        return {"tools": run.tools if run else {}}
    if action == "ctx":
        return {
            "messages": [
                dict(
                    index=i, role=m.role, chars=len(m.text), preview=m.text[:160].replace("\n", " ")
                )
                for i, m in enumerate(g.agent(caller).messages())
            ]
        }
    raise KeyError(action)


async def operation(owner, op, body):
    """Apply the same topology limits and idempotency keys to Python and CLI launches."""
    g, run = owner.graph, owner.run
    if op == "commit_step" and run and not run.closed:
        raise RuntimeError("live turns must commit with their lease")
    if op in ("spawn", "append", "record") and run and not run.closed:
        profile = body["profile"] if op == "spawn" else g.agent(body["agent_id"]).profile
        body = {**body, "snapshot_workdir": run.snapshot(profile, body.get("snapshot_workdir"))}
    if op in ("spawn", "fork") and run and not run.closed:
        parent_id = body.get("agent_id" if op == "fork" else "parent")
        key = body.get("key")
        if key is not None and (existing := g._spawn_keys.get((parent_id, key))):
            return existing
        if parent_id:
            parent = g.agent(parent_id)
            profile = body.get("profile") or parent.profile
            task = body.get("task") or ""
            reason = await run.policies.invoke("before_launch", parent, task, profile)
            if reason:
                raise PermissionError(reason)
            if run.closed:
                raise RuntimeError("run ended")
    return g.dispatch(op, body)


def _resolve_at(parent, ref):
    if ref == "head":
        return parent.head.sha
    if not isinstance(ref, str) or not ref:
        raise ValueError("expected head or a SHA prefix")
    matches = [n.sha for n in parent.history if n.sha.startswith(ref)]
    if not matches:
        raise ValueError(f"node {ref!r} is not in the caller's history")
    if len(matches) != 1:
        raise ValueError(f"ambiguous SHA prefix {ref!r}")
    return matches[0]


async def spawn(run, parent, body):
    task = body["task"].strip()
    if not task:
        raise ValueError("task is required")
    spec = body.get("harness")
    # A pinned host is not itself an executable profile. Never try to run
    # its placeholder profile name ("root") as a command.
    if parent and parent.id == run.owner.pin and not spec and not body.get("profile"):
        spec = run.default or "claude"
    default = parent.profile if parent else next(iter(run.profiles), "worker")
    profile = body.get("profile") or spec or default
    if run.profiles and profile not in run.profiles and not spec:
        raise ValueError(f"unknown profile {profile!r}")
    kwargs = dict(
        task=task,
        profile=profile,
        name=body.get("name"),
        key=body.get("key"),
        workdir=body.get("workdir"),
    )
    if body.get("at") is not None:
        if not body.get("fork"):
            raise ValueError("--at requires --fork")
        if body.get("shared_workdir"):
            raise ValueError("--at cannot be combined with --shared-workdir")
    if body.get("fork"):
        if not parent:
            raise ValueError("--fork requires a caller")
        op = "fork"
        kwargs.update(agent_id=parent.id, shared_workdir=body.get("shared_workdir", False))
        if body.get("at") is not None:
            # Resolve before a launch policy can suspend and let the head move.
            kwargs["at"] = _resolve_at(parent, body["at"])
    else:
        op = "spawn"
        kwargs.update(
            parent=parent.id if parent else None,
            meta={"harness": spec} if spec else {},
        )
    child = run.graph.agent(await operation(run.owner, op, kwargs))
    if op == "fork" and spec and "harness" not in child.meta:
        child.tag(harness=spec)
    return dict(id=child.id, name=child.name, profile=child.profile)


def authorize(run, caller, attempt, controller):
    lease = run.active.get(caller)
    if attempt is not None:
        if not lease or lease.id != attempt:
            raise RuntimeError("stale lease")
        if controller is not None:
            raise PermissionError("cannot combine controller and lease credentials")
    elif run.owner.pin or controller is not None:
        if (
            not run.controller
            or caller != run.owner.pin
            or not compare_digest(controller or "", run.controller)
        ):
            raise PermissionError("pinned controller credential required")
    if lease:
        lease.check()
    return lease


async def command(run, action, caller, body, attempt, controller=None):
    g = run.graph
    lease = authorize(run, caller, attempt, controller)
    a = g.agent(caller) if caller else None
    if action == "capture":
        if not controller:
            raise PermissionError("pinned controller credential required")
        from .capture import capture

        return await capture(run, a, body)
    if action.startswith("exec/"):
        if not controller and not attempt:
            raise PermissionError("controller or active turn credential required")
        return execution.apply(run, a, lease, action, body)
    if action.startswith("tool/"):
        return {"result": await run.tool(action[5:], body, caller)}
    if action == "spawn":
        return await spawn(run, a, body)
    if action == "put":
        key, created = g.put(
            body["key"], body["value"], author=caller, if_absent=body.get("if_absent", False)
        )
        if not created:
            return dict(created=False, key=key, existing=g.get(key))
        return dict(created=True, key=key)
    if action == "send":
        target = body["target"]
        if target not in g._agents and sum(x.name == target for x in g.agents()) > 1:
            raise ValueError(f"ambiguous agent name {target!r}; pass the agent id")
        dest = g.agent(target)
        prefix = f"[from {a.name} ({caller})]: " if a else ""
        dest.inject(prefix + body["message"], from_agent_id=caller, reason="send")
        return dict(ok=True, target=dest.id)
    if not a:
        raise ValueError("missing agent id")
    if action in ("idle", "done", "node"):
        if not lease or not attempt:
            raise RuntimeError("active turn credential required")
        if action == "node":
            return dict(ok=True, sha=turns.record(lease, body))
        setattr(lease, action, True)
        return dict(ok=True, state=action.upper())
    if action == "watch":
        a.watch(body["prefix"], match=body.get("match"))
    elif action == "unwatch":
        a.unwatch(body["prefix"])
    elif action == "drop":
        a.drop(body["index"])
    elif action == "replace":
        a.replace(body["index"], body["text"])
    else:
        raise KeyError(action)
    return {"ok": True}
