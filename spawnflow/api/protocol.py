"""Shared wire codecs. No imports of FastAPI or server state."""

from dataclasses import asdict, fields

from ..graph import Agent
from ..harness import BashHarness, ClaudeCodeHarness, CodexHarness, LocalBashRunner, ShellHarness
from ..harness.shell import _parse_claude_line, _parse_codex_line, _parse_pi_line
from ..hooks import BUILTINS

# v3 requires controller preflight and explicit capture ownership.
PROTOCOL_VERSION = 3
PARSERS = {
    "claude": _parse_claude_line,
    "codex": _parse_codex_line,
    "pi": _parse_pi_line,
    "plain": None,
}


def describe_hook(hook, index):
    if type(hook) not in BUILTINS.values():
        return {
            "callback": index,
            "methods": [
                name
                for name in ("before_step", "before_launch", "after_event")
                if callable(getattr(hook, name, None))
            ],
        }
    config = {}
    for field in fields(hook):
        if not field.name.startswith("_"):
            value = getattr(hook, field.name)
            if isinstance(value, Agent):
                value = value.id
            if isinstance(value, set):
                value = sorted(value)
            config[field.name] = value
    return {"type": type(hook).__name__, "config": config}


def describe_harness(harness):
    """None means a Python capability that must stay with its registering session."""
    if type(harness) is ClaudeCodeHarness:
        harness = ShellHarness.claude(**asdict(harness))
    if type(harness) is CodexHarness:
        harness = ShellHarness.codex(**asdict(harness))
    if type(harness) is ShellHarness:
        for key, parser in PARSERS.items():
            if harness.parse_line is parser:
                return {"shell": {**asdict(harness), "parse_line": key}}
    if (
        type(harness) is BashHarness
        and harness.client is None
        and type(harness.runner) is LocalBashRunner
    ):
        return {
            "bash": {
                "model": harness.model,
                "reasoning_effort": harness.reasoning_effort,
                "require_bash": harness.require_bash,
            },
            "max_output_chars": harness.runner.max_output_chars,
        }
    return None


def build_harness(spec):
    if isinstance(spec, str):
        return ShellHarness.from_spec(spec)
    if "shell" in spec:
        config = spec["shell"]
        return ShellHarness(**{**config, "parse_line": PARSERS[config["parse_line"]]})
    return BashHarness(
        **spec["bash"], runner=LocalBashRunner(max_output_chars=spec["max_output_chars"])
    )


def unpack(response):
    if response.is_success:
        return response.json()
    if response.headers.get("content-type", "").startswith("application/json"):
        data = response.json()
        cls = {"KeyError": KeyError, "PermissionError": PermissionError, "ValueError": ValueError}
        raise cls.get(data.get("type"), RuntimeError)(data.get("error") or data.get("detail"))
    response.raise_for_status()
