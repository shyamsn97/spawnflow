"""Standalone stdlib-only `spawnflow` CLI client (copied verbatim into `.spawnflow/bin/spawnflow`)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def _request(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    base = os.environ.get("SPAWNFLOW_URL", "").rstrip("/")
    if not base:
        print("error: SPAWNFLOW_URL is not set", file=sys.stderr)
        sys.exit(2)
    url = base + path
    headers = {"Accept": "application/json"}
    agent_id = os.environ.get("SPAWNFLOW_AGENT_ID")
    if agent_id:
        headers["X-RLM-Agent-Id"] = agent_id
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, {"error": raw}


def _die_if_err(code: int, payload: Any) -> None:
    if code >= 400:
        msg = payload.get("error", payload) if isinstance(payload, dict) else payload
        print(f"error ({code}): {msg}", file=sys.stderr)
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="spawnflow")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="Print spawnflow version")
    sub.add_parser("idle", help="Transition to IDLE (0 tokens)")

    sp = sub.add_parser("spawn", help="Spawn a child agent (use --fork to share context zero-copy)")
    sp.add_argument("--profile", default=None)
    sp.add_argument("--name", default=None)
    sp.add_argument("--key", default=None)
    sp.add_argument("--workdir", default=None)
    sp.add_argument(
        "--fork", action="store_true", help="Clone current context zero-copy into child"
    )
    sp.add_argument(
        "--shared-workdir",
        action="store_true",
        help="With --fork, share parent's workdir instead of copying it",
    )
    sp.add_argument("task", nargs="+")

    sub.add_parser("status", help="List agents and their states")

    sd = sub.add_parser("send", help="Wake/message a specific agent")
    sd.add_argument("target")
    sd.add_argument("message", nargs="+")

    pt = sub.add_parser("put", help="Write to shared KV (trailing '/' appends)")
    pt.add_argument("--if-absent", action="store_true")
    pt.add_argument("key")
    pt.add_argument("value", nargs="*")

    gt = sub.add_parser("get", help="Read a KV entry")
    gt.add_argument("key")

    ls = sub.add_parser("list", help="List KV entries under prefix")
    ls.add_argument("prefix", nargs="?", default="")

    wt = sub.add_parser("watch", help="Wake on KV writes under prefix")
    wt.add_argument("prefix")
    wt.add_argument("--match", default=None)

    uw = sub.add_parser("unwatch", help="Stop watching prefix")
    uw.add_argument("prefix")

    sub.add_parser("ctx", help="Inspect current context messages")

    dr = sub.add_parser("drop", help="Drop a message from context by index")
    dr.add_argument("index", type=int)

    rp = sub.add_parser("replace", help="Replace a context message by index")
    rp.add_argument("index", type=int)
    rp.add_argument("text", nargs="+")

    sub.add_parser("tools", help="List available host Python tools")

    cl = sub.add_parser("call", help="Invoke a host Python tool")
    cl.add_argument("name")
    cl.add_argument("args", nargs="?", default="{}")

    args = p.parse_args(argv)

    if args.cmd == "version":
        try:
            print(importlib.metadata.version("spawnflow"))
        except importlib.metadata.PackageNotFoundError:
            print("0.0.0-dev")
        return

    if args.cmd == "idle":
        code, res = _request("POST", "/idle", {})
        _die_if_err(code, res)
        print("IDLE")
        return

    if args.cmd == "spawn":
        code, res = _request(
            "POST",
            "/spawn",
            {
                "profile": args.profile,
                "name": args.name,
                "key": args.key,
                "workdir": args.workdir,
                "fork": args.fork,
                "shared_workdir": args.shared_workdir,
                "task": " ".join(args.task),
            },
        )
        _die_if_err(code, res)
        print(f"{res['id']} ({res['name']})")
        return

    if args.cmd == "status":
        code, res = _request("GET", "/status")
        _die_if_err(code, res)
        for a in res.get("agents", []):
            print(f"{a['id']}\t{a['name']}\t{a['profile']}\t{a['state']}\t{a['workdir']}")
        return

    if args.cmd == "send":
        code, res = _request(
            "POST",
            "/send",
            {"target": args.target, "message": " ".join(args.message)},
        )
        _die_if_err(code, res)
        print(f"sent to {res['target']}")
        return

    if args.cmd == "put":
        val = " ".join(args.value) if args.value else sys.stdin.read()
        code, res = _request(
            "POST",
            "/put",
            {"key": args.key, "value": val, "if_absent": args.if_absent},
        )
        if code == 409:
            print(f"already exists: {res.get('key')} = {res.get('existing')}", file=sys.stderr)
            sys.exit(1)
        _die_if_err(code, res)
        print(res["key"])
        return

    if args.cmd == "get":
        q = urllib.parse.urlencode({"key": args.key})
        code, res = _request("GET", f"/get?{q}")
        _die_if_err(code, res)
        print(res.get("value", ""))
        return

    if args.cmd == "list":
        q = urllib.parse.urlencode({"prefix": args.prefix})
        code, res = _request("GET", f"/list?{q}")
        _die_if_err(code, res)
        for e in res.get("entries", []):
            preview = str(e.get("value", "")).replace("\n", " ")[:120]
            print(f"{e['key']}\t{e.get('author') or 'host'}\t{preview}")
        return

    if args.cmd == "watch":
        code, res = _request("POST", "/watch", {"prefix": args.prefix, "match": args.match})
        _die_if_err(code, res)
        print(f"watching {args.prefix}")
        return

    if args.cmd == "unwatch":
        code, res = _request("POST", "/unwatch", {"prefix": args.prefix})
        _die_if_err(code, res)
        print(f"unwatched {args.prefix}")
        return

    if args.cmd == "ctx":
        code, res = _request("GET", "/ctx")
        _die_if_err(code, res)
        for m in res.get("messages", []):
            print(f"[{m['index']}] {m['role']} ({m['chars']} chars): {m['preview']}")
        return

    if args.cmd == "drop":
        code, res = _request("POST", "/drop", {"index": args.index})
        _die_if_err(code, res)
        print(f"dropped {args.index}")
        return

    if args.cmd == "replace":
        code, res = _request("POST", "/replace", {"index": args.index, "text": " ".join(args.text)})
        _die_if_err(code, res)
        print(f"replaced {args.index}")
        return

    if args.cmd == "tools":
        code, res = _request("GET", "/tools")
        _die_if_err(code, res)
        for name, meta in res.get("tools", {}).items():
            doc = f" — {meta['doc']}" if meta.get("doc") else ""
            print(f"{name}{meta.get('signature', '()')}{doc}")
        return

    if args.cmd == "call":
        raw_args = sys.stdin.read() if args.args == "-" else args.args
        try:
            payload = json.loads(raw_args)
        except ValueError as exc:
            print(f"error: args must be JSON ({exc})", file=sys.stderr)
            sys.exit(2)
        code, res = _request("POST", f"/tool/{args.name}", payload)
        _die_if_err(code, res)
        out = res.get("result")
        print(out if isinstance(out, str) else json.dumps(out))
        return


if __name__ == "__main__":
    main()
