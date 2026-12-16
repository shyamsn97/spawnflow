"""Run the real Claude Code plugin and MCP server against a local Messages stub."""

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from spawnflow import Graph


class Messages(BaseHTTPRequestHandler):
    def do_POST(self):
        if not self.path.startswith("/v1/messages"):
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        names = [tool["name"] for tool in request.get("tools", [])]
        calls = [
            ("spawnflow_spawn", {"key": "hash", "name": "hasher", "task": "Hash sample.txt"}),
            ("spawnflow_wait", {"targets": ["hasher"]}),
        ]
        step = sum(m["role"] == "assistant" for m in request["messages"])
        if names and step < len(calls):
            suffix, args = calls[step]
            name = next((n for n in names if n.endswith("__" + suffix)), None)
            assert name, names
            block = dict(type="tool_use", id=f"toolu_{step}", name=name, input=args)
        else:
            block = dict(type="text", text="Finished.")
        message = dict(
            id=f"msg_{step}",
            type="message",
            role="assistant",
            model=request["model"],
            usage={"input_tokens": 12, "output_tokens": 10},
        )
        reason = "tool_use" if block["type"] == "tool_use" else "end_turn"
        self.send_response(200)
        if request.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(kind, **data):
                payload = json.dumps(dict(type=kind, **data))
                self.wfile.write(f"event: {kind}\ndata: {payload}\n\n".encode())

            emit("message_start", message=dict(message, content=[], stop_reason=None))
            if "input" in block:
                emit("content_block_start", index=0, content_block={**block, "input": {}})
                delta = dict(type="input_json_delta", partial_json=json.dumps(block["input"]))
            else:
                emit("content_block_start", index=0, content_block=dict(type="text", text=""))
                delta = dict(type="text_delta", text=block["text"])
            emit("content_block_delta", index=0, delta=delta)
            emit("content_block_stop", index=0)
            emit("message_delta", delta={"stop_reason": reason}, usage={"output_tokens": 10})
            emit("message_stop")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(dict(message, content=[block], stop_reason=reason)).encode()
            )


@pytest.mark.skipif(not shutil.which("claude"), reason="Claude Code not installed")
@pytest.mark.timeout(90)
def test_claude_plugin_example(tmp_path):
    script = Path(__file__).parents[1] / "examples/graph/08_claude_plugin.py"
    with ThreadingHTTPServer(("127.0.0.1", 0), Messages) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                [sys.executable, str(script)],
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": str(tmp_path),
                    "TMPDIR": str(tmp_path),
                    "SPAWNFLOW_DAEMON_HOME": os.environ["SPAWNFLOW_DAEMON_HOME"],
                    "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "ANTHROPIC_API_KEY": "local-test",
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
                },
                check=True,
                timeout=70,
            )
        finally:
            server.shutdown()
    (directory,) = tmp_path.glob("spawnflow-plugin-*")
    graph = Graph.open(directory / "graph", readonly=True)
    root = graph.agent("root")
    assert root.last_message == "Finished."
    calls = [c["name"].split("__")[-1] for m in root.messages() for c in m.all_tool_calls]
    assert calls == ["spawnflow_spawn", "spawnflow_wait"]
    worker, branch = graph.agent("hasher"), graph.agent("verify")
    assert worker.parent_id == branch.parent_id == root.id
    assert not (directory / "graph/.daemon.json").exists()
    assert branch.meta["at"] == root.head.parent
    assert all(m.text != "Finished." for m in branch.messages())
    assert branch.workdir != root.workdir
    assert branch.read_file("sample.txt") != (root.workdir / "sample.txt").read_text()
    assert branch.read_file("verified.txt").strip() == worker.last_message
