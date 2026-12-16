"""Bundled guidance selection and the prompt text owned by spawnflow."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from .skills import Skill, bundled_skill_dir, format_skills_prompt

Guidance = Literal["none", "minimal", "full"] | Sequence[str]
SECTIONS = ("protocol", "delegation", "coordination", "context", "map-reduce", "research")
_PRESETS = {"none": (), "minimal": ("protocol",), "full": SECTIONS}


@cache
def _section(name: str) -> str:
    path = bundled_skill_dir() / "references" / f"{name}.md"
    return path.read_text(encoding="utf-8").strip()


def resolve_guidance(selection: Guidance = "minimal") -> dict[str, str]:
    """Resolve exact section names, preserving order. Never treat a name as a path."""
    if isinstance(selection, str):
        if selection not in _PRESETS:
            raise ValueError(
                f"Unknown guidance {selection!r}. Use {', '.join(_PRESETS)} or a list of: "
                + ", ".join(SECTIONS)
            )
        selection = _PRESETS[selection]
    elif not isinstance(selection, Sequence):
        raise TypeError("guidance must be a preset or a sequence of section names")
    sections = {}
    for name in selection:
        if name not in SECTIONS:
            raise ValueError(
                f"Unknown guidance section {name!r}. Choose from: {', '.join(SECTIONS)}"
            )
        sections[name] = _section(name)
    return sections


@dataclass(frozen=True)
class PromptPreview:
    """Fresh-session inputs, excluding the external harness's own instructions."""

    sections: tuple[str, ...]
    channel: Literal["system", "append-system", "task-prefix", "none", "custom"]
    instructions: str
    prompt: str
    skill_catalog: str


def _native_skills(kind: str, workdir: Path) -> set[Path]:
    """Match actual files (including symlinked installs), not just skill names."""
    if kind == "claude":
        roots = [Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "skills"]
        roots.append(workdir / ".claude" / "skills")
    elif kind == "codex":
        roots = [Path(os.getenv("CODEX_HOME") or Path.home() / ".codex") / "skills"]
        roots.extend([Path.home() / ".agents/skills", workdir / ".agents/skills"])
    else:
        return set()
    return {path.resolve() for root in roots for path in root.glob("*/SKILL.md")}


def render_prompt(
    task: str,
    system: str,
    guidance: dict[str, str],
    skills: Sequence[Skill],
    *,
    kind: str,
    workdir: Path,
    contract: str = "",
) -> PromptPreview:
    """Use the same composition for previews and actual harness delivery."""
    native = _native_skills(kind, workdir) if skills else set()
    catalog = format_skills_prompt([s for s in skills if s.path not in native])
    parts = (contract, *guidance.values(), system, catalog)
    instructions = "\n\n".join(part for part in parts if part)
    channel: Literal["system", "append-system", "task-prefix", "none", "custom"]
    if kind == "custom":
        channel = "custom"
    elif not instructions:
        channel = "none"
    elif kind == "bash":
        channel = "system"
    elif kind == "claude":
        channel = "append-system"
    else:
        channel = "task-prefix"
        task = f"Instructions:\n{instructions}\n\nTask:\n{task}"
    return PromptPreview(tuple(guidance), channel, instructions, task, catalog)
