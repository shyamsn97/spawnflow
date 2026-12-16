"""Reserve local Bash work before it starts. Only the caller executes Bash."""

import json
import re
from pathlib import Path

from ..graph import NodeState
from ..graph.store import _atomic_write


def _marker(graph, key):
    return graph.dir / ".attempts" / f"exec-{key}.pending"


def _interrupted(agent, attempt):
    key = attempt["execution_id"]
    source = f"exec:{key}"
    if any(n.meta.get("source_id") == source for n in agent.history):
        return  # committed just before losing the acknowledgement
    agent.append(
        attempt["command"],
        cwd=attempt["cwd"],
        source_id=source,
        outcome={"status": "unknown"},
        snapshot_workdir=False,
        gaps=[f"interrupted exec {key}; verify side effects before continuing"],
    )


def recover(graph):
    for marker in (graph.dir / ".attempts").glob("exec-*.pending"):
        attempt = json.loads(marker.read_text())
        _interrupted(graph.agent(attempt["agent_id"]), attempt)
        marker.unlink()


def interrupt(run):
    if attempt := run.executions.get(run.owner.pin):
        _interrupted(run.graph.agent(run.owner.pin), attempt)
        _marker(run.graph, attempt["execution_id"]).unlink(missing_ok=True)
    run.executions.clear()


def _workspace(agent, lease):
    workspace = agent.workdir.resolve()
    if not lease and workspace != agent.workdir:
        raise ValueError("pinned controller workspace has changed")
    return workspace


def _start(run, agent, lease, body, key):
    if agent.state == NodeState.DONE:
        raise ValueError("cannot execute for a finished agent")
    command = body.get("command")
    if not isinstance(command, str) or not command.strip() or "\0" in command:
        raise ValueError("expected a Bash command")
    workspace = _workspace(agent, lease)
    cwd = Path(body.get("cwd", ""))
    if (
        not cwd.is_absolute()
        or not cwd.is_dir()
        or cwd.resolve() != cwd
        or not cwd.is_relative_to(workspace)
        or (cwd.is_relative_to(run.graph.dir) and not run.graph.store.is_managed_workdir(workspace))
    ):
        raise ValueError(f"cwd must be within the agent workspace {workspace}")
    if body.get("graph_dir") and Path(body["graph_dir"]).resolve() != run.graph.dir:
        raise ValueError("wrong graph for this attachment")
    requested = body.get("snapshot")
    if requested is not None and not isinstance(requested, bool):
        raise ValueError("snapshot must be a boolean")
    snapshot = run.snapshot(agent.profile, requested)
    # An installed hook owns the Bash invocation even when the user writes
    # `spawnflow exec` inside it. Ordinary controller shells still append.
    hooked = not lease and any(
        call.get("name") == "bash" for call in (agent.meta.get("pending_calls") or {}).values()
    )
    append = not hooked and body.get("auto_capture") is not True
    if append:
        if agent.id in run.executions:
            raise RuntimeError("another exec is already in progress")
        attempt = dict(
            execution_id=key,
            agent_id=agent.id,
            command=command,
            cwd=str(cwd.relative_to(workspace)),
            snapshot=snapshot,
        )
        if not lease:  # workers already have a durable pending-turn marker
            _atomic_write(_marker(run.graph, key), json.dumps(attempt).encode())
        run.executions[agent.id] = attempt
    return dict(execution_id=key, cwd=str(cwd), snapshot=snapshot, append=append)


def apply(run, agent, lease, action, body):
    key = body.get("execution_id")
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("invalid execution_id")
    # An authenticated reconnect can acknowledge a committed controller result,
    # but never start the command again. Worker receipts expire with their lease.
    scope = lease.id if lease else agent.id
    if scope not in run.receipts:
        run.receipts[scope] = (
            {}
            if lease
            else {
                n.meta["source_id"].removeprefix("exec:"): n.sha
                for n in agent.history
                if n.agent_id == agent.id and n.meta.get("source_id", "").startswith("exec:")
            }
        )
    receipts = run.receipts[scope]
    if action == "exec/complete":
        if type(body.get("exit_code")) is not int or not isinstance(body.get("output"), str):
            raise ValueError("expected output and exit_code")
    if key in receipts:
        if action == "exec/complete" and (sha := receipts[key]):
            observed = agent.messages(at=sha)[-1]
            if (
                observed.text == body["output"]
                and observed.outcome.get("exit_code") == body["exit_code"]
            ):
                return {"ok": True, "sha": sha}
        raise ValueError("conflicting execution result")
    if action == "exec/start":
        return _start(run, agent, lease, body, key)
    if action not in ("exec/complete", "exec/cancel"):
        raise KeyError(action)
    attempt = run.executions.get(agent.id)
    if not attempt or attempt["execution_id"] != key:
        raise RuntimeError("no matching pending execution")
    result = {"ok": True}
    if action == "exec/complete":
        _workspace(agent, lease)
        node = agent.append(
            attempt["command"],
            body["output"],
            exit_code=body["exit_code"],
            outcome={"status": "error" if body["exit_code"] else "ok"},
            cwd=attempt["cwd"],
            snapshot_workdir=attempt["snapshot"],
            source_id=f"exec:{key}",
        )
        receipts[key] = node.sha
        if lease:
            lease.recorded = True
        result["sha"] = node.sha
    else:
        receipts[key] = None
        if body.get("started", True):
            _interrupted(agent, attempt)
    del run.executions[agent.id]
    if not lease:
        _marker(run.graph, key).unlink(missing_ok=True)
    return result
