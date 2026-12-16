"""Agent Skills (`SKILL.md`) discovery and progressive-disclosure prompt formatting."""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    """Metadata for one `SKILL.md` skill (progressive disclosure: body loaded on demand)."""

    name: str
    description: str
    path: Path


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def parse_skill(path: str | Path) -> Skill:
    """Parse `name` and `description` from a `SKILL.md` file's YAML frontmatter (stdlib-only)."""
    p = Path(path).resolve()
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()

    meta: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        end_idx = None
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                end_idx = i
                break
        if end_idx is not None:
            cur_key: str | None = None
            cur_buf: list[str] = []
            for raw in lines[1:end_idx]:
                if cur_key is not None and (raw.startswith(" ") or raw.startswith("\t")):
                    cur_buf.append(raw.strip())
                    continue
                if cur_key is not None:
                    meta[cur_key] = " ".join(x for x in cur_buf if x).strip()
                    cur_key = None
                    cur_buf = []
                if ":" in raw:
                    k, v = raw.split(":", 1)
                    key = k.strip().lower()
                    val = v.strip()
                    if val in (">", "|", ">-", "|-", ""):
                        cur_key = key
                        cur_buf = []
                    else:
                        meta[key] = _strip_quotes(val)
            if cur_key is not None:
                meta[cur_key] = " ".join(x for x in cur_buf if x).strip()

    # A missing description must not promote the first instruction into the catalog.
    return Skill(
        name=meta.get("name") or p.parent.name, description=meta.get("description", ""), path=p
    )


def discover_skills(sources: Iterable[str | Path]) -> list[Skill]:
    """Discover `SKILL.md` files from file paths, skill dirs, or parent skill directories."""
    found: list[Skill] = []
    seen: set[Path] = set()

    def _add(skill_file: Path) -> None:
        resolved = skill_file.resolve()
        if resolved in seen or not resolved.is_file():
            return
        seen.add(resolved)
        found.append(parse_skill(resolved))

    for src in sources:
        p = Path(src).expanduser()
        if not p.exists():
            continue
        if p.is_file():
            _add(p)
        elif p.is_dir():
            direct = p / "SKILL.md"
            if direct.is_file():
                _add(direct)
            else:
                for child in sorted(p.iterdir()):
                    if child.is_dir() and (child / "SKILL.md").is_file():
                        _add(child / "SKILL.md")
    return found


def format_skills_prompt(skills: Sequence[Skill]) -> str:
    """Format a compact progressive-disclosure `<available_skills>` catalog for an agent prompt."""
    if not skills:
        return ""
    lines = [
        "<available_skills>",
        "When a skill below is relevant to your task, read its full `SKILL.md` via bash (`cat <path>`) before acting.",
    ]
    for s in skills:
        desc = f" — {s.description}" if s.description else ""
        lines.append(f"- `{s.name}` (`{s.path}`){desc}")
    lines.append("</available_skills>")
    return "\n".join(lines)


def bundled_skill_dir() -> Path:
    """Return the directory containing the bundled `spawnflow` skill (`SKILL.md`)."""
    return Path(__file__).resolve().parent / "spawnflow"


def install_skill(target: str = "all", *, base_home: Path | None = None) -> list[Path]:
    """Install the entry point and its references, returning the entry point paths."""
    src = bundled_skill_dir()
    home = base_home or Path.home()
    targets = {
        name: home / f".{name}" / "skills" / "spawnflow" / "SKILL.md"
        for name in ("cursor", "claude", "codex")
    }
    chosen = list(targets.values()) if target == "all" else [targets[target]]
    for dst in chosen:
        if dst.parent.resolve() == src:
            continue  # Already linked to the bundled skill.
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "references", dst.parent / "references", dirs_exist_ok=True)
        shutil.copy2(src / "SKILL.md", dst)
    return chosen


__all__ = [
    "Skill",
    "bundled_skill_dir",
    "discover_skills",
    "format_skills_prompt",
    "install_skill",
    "parse_skill",
]
