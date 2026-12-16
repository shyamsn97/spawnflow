"""Line-delimited MCP stdio adapter for an existing Spawnflow attachment."""

from __future__ import annotations

import json
import os
import re
import sys
import time

from .main import _TRANSPORT_ERRORS, _request

_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
_TEXT = {"type": "string", "minLength": 1}
_LAUNCH = {
    "task": _TEXT,
    "key": {**_TEXT, "description": "Stable per-parent launch key. Reuse only for retries."},
    "name": _TEXT,
    "harness": {
        **_TEXT,
        "pattern": r"^(claude|codex|pi)(:[A-Za-z0-9][A-Za-z0-9._/-]*)?$",
        "description": "Preset, optionally with :model. Omit for the run or parent default.",
    },
    # With no configured profiles the Engine can use a profile as a shell spec.
    "profile": {**_TEXT, "enum": ["claude", "codex", "pi"]},
}


def _tool(name, description, properties, required):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


_TOOLS = [
    _tool("spawnflow_spawn", "Start a fresh child in this workspace.", _LAUNCH, ["task", "key"]),
    _tool(
        "spawnflow_fork",
        "Branch this conversation into a separate workspace, optionally at head or a SHA prefix.",
        {**_LAUNCH, "at": {**_TEXT, "pattern": "^(head|[0-9a-f]+)$"}},
        ["task", "key"],
    ),
    _tool(
        "spawnflow_send",
        "Message an agent by ID or unique name, waking it if idle.",
        {"target": _TEXT, "message": _TEXT},
        ["target", "message"],
    ),
    _tool(
        "spawnflow_wait",
        "Wait for IDs or unique names (default: direct children) to be IDLE or DONE. "
        "Returns states and last replies. Timeout in seconds; 0 polls once.",
        {
            "targets": {"type": "array", "items": _TEXT, "minItems": 1},
            "timeout": {"type": "number", "minimum": 0, "maximum": 120, "default": 30},
        },
        [],
    ),
]


def _validate(schema, args):
    fields = schema["properties"]
    if not isinstance(args, dict) or args.keys() - fields.keys():
        raise ValueError("Expected an object with only the advertised arguments")
    for key in schema["required"]:
        if key not in args:
            raise ValueError(f"Missing {key}")
    for key, value in args.items():
        field = fields[key]
        if key == "timeout":
            valid = type(value) in (int, float) and 0 <= value <= field["maximum"]
        elif key == "targets":
            valid = (
                isinstance(value, list)
                and value
                and all(isinstance(t, str) and t.strip() for t in value)
            )
        else:
            valid = (
                isinstance(value, str)
                and value.strip()
                and ("enum" not in field or value in field["enum"])
                and ("pattern" not in field or re.fullmatch(field["pattern"], value))
            )
        if not valid:
            raise ValueError(f"Invalid {key}")


def _engine(path, body=None):
    try:
        code, data = _request("GET" if body is None else "POST", path, body)
    except _TRANSPORT_ERRORS:
        raise ValueError("Cannot reach the attached Spawnflow Engine") from None
    if not isinstance(data, dict) or code >= 500:
        raise ValueError(f"Invalid Engine response ({code})")
    if code >= 400 or data.get("error"):
        raise ValueError(data.get("error") or f"Engine request failed ({code})")
    return data


def _wait(caller, targets=None, timeout=30):
    deadline = time.monotonic() + timeout
    messages = True
    while True:
        agents = _engine("/status?messages=1" if messages else "/status")["agents"]
        by_id = {a["id"]: a for a in agents}
        if caller not in by_id:
            raise ValueError("Caller is not attached to this graph")
        if targets is None:
            watched = [a for a in agents if a["parent_id"] == caller]
        else:
            watched = []
            for target in targets:
                matches = (
                    [by_id[target]]
                    if target in by_id
                    else [a for a in agents if a["name"] == target]
                )
                if len(matches) != 1:
                    raise ValueError(f"Unknown or ambiguous target {target!r}; use an agent ID")
                watched.append(matches[0])
        running = any(a["state"] not in ("IDLE", "DONE") for a in watched)
        remaining = deadline - time.monotonic()
        if not running or remaining <= 0:
            # Recheck state and replies together, without loading histories on every poll.
            if not messages:
                messages = True
                continue
            return {
                "timed_out": running,
                "agents": [
                    {
                        "id": a["id"],
                        "name": a["name"],
                        "state": a["state"],
                        "last_message": None if a["state"] == "RUNNING" else a.get("last_message"),
                    }
                    for a in watched
                ],
            }
        messages = False
        time.sleep(min(remaining, 0.25))


def _call(name, args):
    caller = os.environ.get("SPAWNFLOW_AGENT_ID", "")
    credential = os.environ.get("SPAWNFLOW_LEASE", os.environ.get("SPAWNFLOW_CONTROLLER", ""))
    url = os.environ.get("SPAWNFLOW_URL", "")
    if not (
        caller.strip()
        and credential.strip()
        and re.fullmatch(r"https?://[^/?#@\s]+/graphs/[\w-]+/?", url)
    ):
        raise ValueError("Launch Claude with a spawnflow up attachment or a managed worker lease")
    if name == "spawnflow_wait":
        return _wait(caller, **args)
    if name == "spawnflow_send":
        return {"target": _engine("/send", args)["target"]}
    child = _engine("/spawn", {**args, "fork": name == "spawnflow_fork"})
    return {"id": child["id"], "name": child["name"]}


def _error(code, message):
    return {"error": {"code": code, "message": message}}


def _dispatch(method, params):
    if not isinstance(params, dict):
        return _error(-32602, "Invalid params")
    if method == "initialize":
        version = params.get("protocolVersion")
        return {
            "result": {
                "protocolVersion": version if version in _VERSIONS else _VERSIONS[-1],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "spawnflow", "version": "0.1.0"},
            }
        }
    if method == "ping":
        return {"result": {}}
    if method == "tools/list":
        return {"result": {"tools": _TOOLS}}
    if method != "tools/call":
        return _error(-32601, "Method not found")
    name = params.get("name")
    tool = next((t for t in _TOOLS if t["name"] == name), None)
    if not tool:
        return _error(-32602, "Unknown tool")
    args = params.get("arguments", {})
    try:
        _validate(tool["inputSchema"], args)
        text, failed = json.dumps(_call(name, args)), False
    except ValueError as exc:
        text, failed = str(exc), True
    except (KeyError, TypeError):
        text, failed = "Malformed Engine response", True
    for key in (
        "SPAWNFLOW_CONTROLLER",
        "SPAWNFLOW_LEASE",
        "SPAWNFLOW_ENGINE_TOKEN",
        "SPAWNFLOW_WORKER_TOKEN",
        "SPAWNFLOW_URL",
    ):
        if secret := os.environ.get(key):
            text = text.replace(secret, "[redacted]")
    return {"result": {"content": [{"type": "text", "text": text}], "isError": failed}}


def main():
    for line in sys.stdin.buffer:
        request_id = None
        try:
            request = json.loads(line)
        except (ValueError, RecursionError):
            reply = _error(-32700, "Parse error")
        else:
            if (
                not isinstance(request, dict)
                or request.get("jsonrpc") != "2.0"
                or not isinstance(request.get("method"), str)
            ):
                reply = _error(-32600, "Invalid request")
            elif "id" not in request:
                continue  # Never execute a tool or reply to a notification.
            elif type(request["id"]) not in (str, int):
                reply = _error(-32600, "Invalid request ID")
            else:
                request_id = request["id"]
                reply = _dispatch(request["method"], request.get("params", {}))
        print(json.dumps({"jsonrpc": "2.0", "id": request_id, **reply}), flush=True)


if __name__ == "__main__":
    main()
