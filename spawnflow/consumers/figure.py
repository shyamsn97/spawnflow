"""Hand-written dark-mode SVG and animated GIF renderer for `spawnflow.Graph` (stdlib core)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from ..graph import Agent, Graph, Node
from .timeline import TimelineEntry, kv_events, timeline

BG = "#0d1117"
INK = "#e6edf3"
DIM = "#8b949e"
EDGE = "#30363d"
FORK_EDGE = "#39c5cf"
MSG_EDGE = "#79c0ff"
AGENT_LABEL = "#3fb950"
KV_COLOR = "#39c5cf"

NODE_COLORS: dict[str, str] = {
    "agent": "#58a6ff",  # sky blue — spawned agent root
    "fork": "#39c5cf",  # cyan — zero-copy forked agent root
    "message": "#79c0ff",  # pale blue — send / watch / inject message
    "step": "#bc8cff",  # lavender — model / tool turn
    "idle": "#ffd33d",  # gold — paused in IDLE (0 tokens)
    "done": "#56d364",  # emerald — terminal DONE
}

NODE_SHAPES: dict[str, str] = {
    "agent": "circle",
    "fork": "circle",
    "message": "circle-open",
    "step": "diamond",
    "idle": "star",
    "done": "hexagon",
}

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, monospace"


@dataclass(frozen=True)
class _Pos:
    entry: TimelineEntry
    x: float
    y: float
    r: float


def _marker_radius(node: Node, *, min_r: float, max_r: float) -> float:
    tok = node.usage.input_tokens + node.usage.output_tokens
    frac = min(1.0, math.sqrt(max(0, tok)) / 140.0)
    return min_r + (max_r - min_r) * frac


def _shape_svg(shape: str, cx: float, cy: float, r: float, color: str, opacity: float) -> str:
    op = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    outline = f' stroke="{BG}" stroke-width="1.2"'
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"{outline}{op}/>'
    if shape == "circle-open":
        return (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="{BG}" stroke="{color}" stroke-width="2.0"{op}/>'
        )
    if shape == "diamond":
        pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" fill="{color}"{outline}{op}/>'
    if shape == "square":
        s = r * 1.65
        return (
            f'<rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" '
            f'width="{s:.1f}" height="{s:.1f}" rx="2" fill="{color}"{outline}{op}/>'
        )
    if shape == "hexagon":
        pts = " ".join(
            f"{cx + r * 1.08 * math.cos(math.radians(60 * k - 30)):.1f},"
            f"{cy + r * 1.08 * math.sin(math.radians(60 * k - 30)):.1f}"
            for k in range(6)
        )
        return f'<polygon points="{pts}" fill="{color}"{outline}{op}/>'
    if shape == "star":
        pts_list: list[str] = []
        for k in range(10):
            rad = r * 1.2 if k % 2 == 0 else r * 0.52
            ang = math.radians(36 * k - 90)
            pts_list.append(f"{cx + rad * math.cos(ang):.1f},{cy + rad * math.sin(ang):.1f}")
        return f'<polygon points="{" ".join(pts_list)}" fill="{color}"{outline}{op}/>'
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"{outline}{op}/>'


def _ordered_agents(g: Graph) -> list[Agent]:
    ordered: list[Agent] = []
    seen: set[str] = set()

    def _visit(a: Agent) -> None:
        if a.id in seen:
            return
        seen.add(a.id)
        ordered.append(a)
        for c in a.children():
            _visit(c)

    for top in g.top_level_agents():
        _visit(top)
    for a in g.agents():
        _visit(a)
    return ordered


def run_title(g: Graph) -> str:
    u = g.usage()
    n_agents = len(g.agents())
    cost = f" · ${u.cost_usd:.3f}" if u.cost_usd else ""
    return f"{g.dir.name} · {n_agents} agents · {u.total_tokens:,} tok{cost}"


def graph_svg(
    g: Graph,
    *,
    title: str = "",
    dim_after: int | None = None,
    ring_step: int | None = None,
    width: int = 960,
    height: int = 520,
    show_kv: bool = True,
) -> str:
    """Render a `spawnflow.Graph` as a crisp dark-mode SVG."""
    entries = timeline(g)
    agents = _ordered_agents(g)
    if not agents or not entries:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="{BG}"/>'
            f'<text x="24" y="40" fill="{DIM}" font-family="{SANS}" font-size="14">'
            f"Empty graph</text></svg>"
        )

    puts = kv_events(g) if show_kv else []
    kv_lane_w = 135.0 if puts else 0.0
    margin_l, margin_r, margin_t, margin_b = 36.0, 24.0 + kv_lane_w, 82.0, 32.0
    plot_w = max(120.0, width - margin_l - margin_r)
    plot_h = max(120.0, height - margin_t - margin_b)

    n_cols = len(agents)
    col_x: dict[str, float] = {}
    for i, a in enumerate(agents):
        col_x[a.id] = margin_l + (plot_w * (i + 0.5) / n_cols)

    # Row position per agent's own node index, offset by parent's spawn/fork row
    agent_entries: dict[str, list[TimelineEntry]] = {a.id: [] for a in agents}
    for e in entries:
        agent_entries.setdefault(e.agent_id, []).append(e)

    # Compute logical y (row) per entry:
    # - forked agents start at their exact parent cut-point node row + 1
    # - spawned children start at their parent's latest preceding node row + 1
    row_of_sha: dict[str, int] = {}
    row_of_entry: dict[int, int] = {}
    max_row = 1
    for a in agents:
        a_list = agent_entries.get(a.id, [])
        if not a_list:
            continue
        start_row = 0
        first_e = a_list[0]
        if first_e.kind == "fork" and first_e.node.parent and first_e.node.parent in row_of_sha:
            start_row = row_of_sha[first_e.node.parent] + 1
        elif a.parent_id and a.parent_id in agent_entries:
            first_ts = first_e.ts
            p_list = agent_entries[a.parent_id]
            best_p = p_list[0]
            for pe in p_list:
                if pe.ts <= first_ts:
                    best_p = pe
            start_row = row_of_entry.get(best_p.index, 0) + 1
        for k, e in enumerate(a_list):
            r = start_row + k
            row_of_entry[e.index] = r
            row_of_sha[e.node.sha] = r
            if r > max_row:
                max_row = r

    # Bound marker radius by actual row and column spacing so markers never overlap
    row_step = plot_h / max(1, max_row)
    col_step = plot_w / max(1, n_cols)
    max_r = max(3.6, min(7.5, row_step * 0.36, col_step * 0.24))
    min_r = max(2.8, max_r * 0.65)

    pos_by_idx: dict[int, _Pos] = {}
    pos_by_sha: dict[str, _Pos] = {}
    for e in entries:
        x = col_x[e.agent_id]
        r_idx = row_of_entry.get(e.index, 0)
        y = margin_t + (plot_h * (r_idx / max(1, max_row)))
        p = _Pos(entry=e, x=x, y=y, r=_marker_radius(e.node, min_r=min_r, max_r=max_r))
        pos_by_idx[e.index] = p
        pos_by_sha[e.node.sha] = p

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{BG}"/>',
    ]

    # Title + legend
    hdr = title or run_title(g)
    parts.append(
        f'<text x="20" y="26" fill="{INK}" font-family="{SANS}" font-size="14" '
        f'font-weight="600">{escape(hdr)}</text>'
    )
    lx = 20.0
    for k, label in (
        ("agent", "spawn"),
        ("fork", "fork"),
        ("step", "step"),
        ("message", "msg"),
        ("idle", "idle"),
        ("done", "done"),
    ):
        parts.append(_shape_svg(NODE_SHAPES[k], lx + 5, 44.0, 4.5, NODE_COLORS[k], 1.0))
        parts.append(
            f'<text x="{lx + 14:.1f}" y="47.5" fill="{DIM}" font-family="{SANS}" '
            f'font-size="10.5">{label}</text>'
        )
        lx += 58.0

    # Column labels (agent names aligned cleanly in header strip)
    for a in agents:
        a_list = agent_entries.get(a.id, [])
        if not a_list:
            continue
        p0 = pos_by_idx[a_list[0].index]
        op = 0.25 if (dim_after is not None and a_list[0].index >= dim_after) else 1.0
        lbl = a.name if len(a.name) <= 14 else a.name[:13] + "…"
        parts.append(
            f'<text x="{p0.x:.1f}" y="66.0" text-anchor="middle" '
            f'fill="{AGENT_LABEL}" font-family="{MONO}" font-size="10.5" '
            f'opacity="{op:.2f}">{escape(lbl)}</text>'
        )

    # Vertical chain edges within each agent
    for a in agents:
        a_list = agent_entries.get(a.id, [])
        for prev_e, cur_e in zip(a_list, a_list[1:], strict=False):
            p1, p2 = pos_by_idx[prev_e.index], pos_by_idx[cur_e.index]
            op = 0.18 if (dim_after is not None and cur_e.index >= dim_after) else 0.9
            parts.append(
                f'<line x1="{p1.x:.1f}" y1="{p1.y:.1f}" x2="{p2.x:.1f}" y2="{p2.y:.1f}" '
                f'stroke="{EDGE}" stroke-width="1.8" opacity="{op:.2f}"/>'
            )

    # Cross-agent spawn / fork edges
    for a in agents:
        a_list = agent_entries.get(a.id, [])
        if not a_list:
            continue
        first_e = a_list[0]
        child_p = pos_by_idx[first_e.index]
        is_fork = first_e.kind == "fork"
        src_p: _Pos | None = None
        if is_fork and first_e.node.parent and first_e.node.parent in pos_by_sha:
            src_p = pos_by_sha[first_e.node.parent]
        elif a.parent_id and a.parent_id in agent_entries:
            p_list = agent_entries[a.parent_id]
            src_e = p_list[0]
            for pe in p_list:
                if pe.ts <= first_e.ts:
                    src_e = pe
            src_p = pos_by_idx[src_e.index]
        if src_p is None:
            continue
        color = FORK_EDGE if is_fork else "#58a6ff"
        dash = ' stroke-dasharray="4 3"' if is_fork else ""
        op = 0.16 if (dim_after is not None and first_e.index >= dim_after) else 0.78
        if is_fork:
            # Horizontal-then-down smooth branch curve from the exact cut-point node
            parts.append(
                f'<path d="M {src_p.x:.1f} {src_p.y:.1f} C {child_p.x:.1f} {src_p.y:.1f}, '
                f'{child_p.x:.1f} {src_p.y:.1f}, {child_p.x:.1f} {child_p.y:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.5"{dash} opacity="{op:.2f}"/>'
            )
        else:
            mid_y = (src_p.y + child_p.y) / 2.0
            parts.append(
                f'<path d="M {src_p.x:.1f} {src_p.y:.1f} C {src_p.x:.1f} {mid_y:.1f}, '
                f'{child_p.x:.1f} {mid_y:.1f}, {child_p.x:.1f} {child_p.y:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.5"{dash} opacity="{op:.2f}"/>'
            )

    # Cross-agent `send` message edges
    for e in entries:
        sender_id = e.node.meta.get("from")
        if not sender_id or sender_id not in agent_entries:
            continue
        dst_p = pos_by_idx[e.index]
        s_list = agent_entries[sender_id]
        src_e = s_list[0]
        for se in s_list:
            if se.ts <= e.ts:
                src_e = se
        src_p = pos_by_idx[src_e.index]
        op = 0.14 if (dim_after is not None and e.index >= dim_after) else 0.65
        parts.append(
            f'<line x1="{src_p.x:.1f}" y1="{src_p.y:.1f}" x2="{dst_p.x:.1f}" y2="{dst_p.y:.1f}" '
            f'stroke="{MSG_EDGE}" stroke-width="1.3" stroke-dasharray="3 3" opacity="{op:.2f}"/>'
        )

    # Optional KV lane on right
    if puts:
        lane_x = width - kv_lane_w + 8.0
        parts.append(
            f'<line x1="{lane_x - 8:.1f}" y1="{margin_t - 16:.1f}" '
            f'x2="{lane_x - 8:.1f}" y2="{height - margin_b:.1f}" '
            f'stroke="{EDGE}" stroke-width="1" stroke-dasharray="2 3"/>'
        )
        parts.append(
            f'<text x="{lane_x:.1f}" y="{margin_t - 6:.1f}" fill="{KV_COLOR}" '
            f'font-family="{MONO}" font-size="10.5" font-weight="600">KV writes</text>'
        )
        max_kv = min(len(puts), 14)
        for i, ev in enumerate(puts[:max_kv]):
            ky = margin_t + 14.0 + i * 24.0
            kname = str(ev.data.get("key", ""))
            if len(kname) > 18:
                kname = kname[:17] + "…"
            parts.append(
                f'<rect x="{lane_x:.1f}" y="{ky - 10:.1f}" width="{kv_lane_w - 20:.1f}" '
                f'height="18" rx="4" fill="#161b22" stroke="{KV_COLOR}" stroke-width="0.8"/>'
            )
            parts.append(
                f'<text x="{lane_x + 5:.1f}" y="{ky + 2:.1f}" fill="{INK}" '
                f'font-family="{MONO}" font-size="9.2">{escape(kname)}</text>'
            )

    # Nodes
    for e in entries:
        p = pos_by_idx[e.index]
        op = 0.18 if (dim_after is not None and e.index >= dim_after) else 1.0
        color = NODE_COLORS.get(e.kind, DIM)
        shape = NODE_SHAPES.get(e.kind, "circle")
        parts.append(_shape_svg(shape, p.x, p.y, p.r, color, op))
        if ring_step is not None and e.index == ring_step:
            parts.append(
                f'<circle cx="{p.x:.1f}" cy="{p.y:.1f}" r="{p.r + 5.5:.1f}" '
                f'fill="none" stroke="{INK}" stroke-width="2.2"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def step_svg(g: Graph, step_idx: int, *, width: int = 960, height: int = 520) -> str:
    """Render `g` dimmed after `step_idx` with a focus ring on `step_idx`."""
    entries = timeline(g)
    if not entries:
        return graph_svg(g, width=width, height=height)
    idx = max(0, min(step_idx, len(entries) - 1))
    e = entries[idx]
    title = f"{run_title(g)} · step {idx + 1}/{len(entries)} · {e.title}"
    return graph_svg(
        g,
        title=title,
        dim_after=idx + 1,
        ring_step=idx,
        width=width,
        height=height,
    )


def svg_to_png_bytes(svg: str) -> bytes:
    """Rasterize an SVG string to PNG bytes via `cairosvg`."""
    import cairosvg

    return bytes(cairosvg.svg2png(bytestring=svg.encode("utf-8")))


def render_gif(
    g: Graph,
    out_path: str | Path,
    *,
    max_frames: int = 40,
    duration_ms: int = 350,
    width: int = 960,
    height: int = 520,
) -> Path:
    """Render an animated GIF stepping through `g`'s timeline."""
    from PIL import Image

    entries = timeline(g)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not entries:
        raise ValueError("cannot render GIF for empty graph")

    n = len(entries)
    if n <= max_frames:
        indices = list(range(n))
    else:
        indices = sorted({round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)})

    frames = [
        Image.open(BytesIO(svg_to_png_bytes(step_svg(g, idx, width=width, height=height)))).convert(
            "RGB"
        )
        for idx in indices
    ]
    durations = [duration_ms] * len(frames)
    durations[-1] = max(1400, duration_ms * 4)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out
