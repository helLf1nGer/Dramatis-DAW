"""Agent-facing SVG visualization of the derived timeline index.

This is a *diagnostic* artifact, not a human DAW UI — it renders the
structure an agent reasons about: scene boundaries, dialogue regions,
SFX derived clips (with peak markers), music/ambience beds, line-energy
anchors, QA issues, and — crucially — the synthetic IDs (``sfx:2:0`` …)
used to address each item. SVG keeps it dependency-free (no matplotlib).
"""

from __future__ import annotations

from xml.sax.saxutils import escape

_WIDTH = 1200
_MARGIN_L = 160
_MARGIN_R = 40
_MARGIN_T = 64
_LANE_H = 40
_LANE_PAD = 6

# Lane order (top → bottom) and colors.
_LANES = ["dialogue", "sfx", "music", "ambience"]
_LANE_COLOR = {
    "dialogue": "#3b6ea5",
    "sfx": "#c4622d",
    "music": "#5a8f5a",
    "ambience": "#7a6aa5",
}


def _esc(text: object) -> str:
    return escape(str(text), {'"': "&quot;", "'": "&apos;"})


def render_timeline_svg(index: dict, issues: list[dict] | None = None) -> str:
    """Render the timeline index dict to a self-contained SVG string."""
    issues = issues or []
    chapter_id = index.get("chapter_id", "?")
    duration = max(
        int(index.get("duration_ms") or 0),
        int(index.get("content_end_ms") or 0),
        1,
    )
    plot_w = _WIDTH - _MARGIN_L - _MARGIN_R
    items = index.get("items", [])
    anchors = index.get("anchors", [])
    warnings = list(index.get("warnings", []))

    lane_y = {name: _MARGIN_T + i * _LANE_H for i, name in enumerate(_LANES)}
    lanes_bottom = _MARGIN_T + len(_LANES) * _LANE_H

    energy_anchors = [a for a in anchors if a.get("kind") == "line_energy_peak"]
    warn_lines = warnings + [
        f"[{i.get('severity', '?')}] {i.get('kind', 'issue')} "
        f"{i.get('item_id', '')}: {i.get('description', '')}"
        for i in issues
    ]
    height = lanes_bottom + 30 + 18 * (len(warn_lines) + 1) + 20

    def x_of(ms: float) -> float:
        return _MARGIN_L + (max(0.0, float(ms)) / duration) * plot_w

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" '
        f'height="{height}" viewBox="0 0 {_WIDTH} {height}" '
        f'font-family="monospace" font-size="11">'
    )
    parts.append(f'<rect width="{_WIDTH}" height="{height}" fill="#fbfbfa"/>')
    parts.append(
        f'<text x="16" y="26" font-size="16" font-weight="bold">'
        f'Timeline — {_esc(chapter_id)}</text>'
    )
    parts.append(
        f'<text x="16" y="44" fill="#666">duration {duration} ms · '
        f'{len(items)} items · {len(anchors)} anchors · '
        f'{len(issues)} issues</text>'
    )

    # --- Time axis ticks (~1 s grid) ---
    step = 1000
    while duration / step > 24:  # keep tick count reasonable
        step *= 2
    t = 0
    while t <= duration:
        xx = x_of(t)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{_MARGIN_T - 8}" x2="{xx:.1f}" '
            f'y2="{lanes_bottom}" stroke="#e4e4e0"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{_MARGIN_T - 12}" fill="#999" '
            f'text-anchor="middle">{t // 1000}s</text>'
        )
        t += step

    # --- Lane labels + baselines ---
    for name in _LANES:
        y = lane_y[name]
        parts.append(
            f'<text x="8" y="{y + _LANE_H / 2 + 4:.0f}" font-weight="bold" '
            f'fill="{_LANE_COLOR[name]}">{name}</text>'
        )
        parts.append(
            f'<line x1="{_MARGIN_L}" y1="{y + _LANE_H:.0f}" '
            f'x2="{_WIDTH - _MARGIN_R}" y2="{y + _LANE_H:.0f}" '
            f'stroke="#eee"/>'
        )

    # --- Scene boundaries (dashed verticals + labels) ---
    for scene in index.get("scenes", []):
        sx = x_of(scene.get("start_ms", 0))
        parts.append(
            f'<line x1="{sx:.1f}" y1="{_MARGIN_T - 8}" x2="{sx:.1f}" '
            f'y2="{lanes_bottom}" stroke="#bbb" stroke-dasharray="4 3"/>'
        )
        label = scene.get("title") or f"scene {scene.get('scene_idx')}"
        parts.append(
            f'<text x="{sx + 3:.1f}" y="{_MARGIN_T + 2}" fill="#888">'
            f'{_esc(label)}</text>'
        )

    # --- Items per lane ---
    for it in items:
        kind = it.get("kind")
        if kind not in lane_y:
            continue
        y = lane_y[kind] + _LANE_PAD
        h = _LANE_H - 2 * _LANE_PAD
        color = _LANE_COLOR[kind]
        item_id = it.get("item_id", "")

        start = _region_start(it)
        dur = _region_duration(it)
        if start is None:
            # Unresolved: still surface the id at the left edge.
            parts.append(
                f'<text x="{_MARGIN_L + 2}" y="{y + h - 2:.0f}" fill="#b00">'
                f'{_esc(item_id)} (unresolved)</text>'
            )
            continue
        x0 = x_of(start)
        w = max(3.0, x_of(start + (dur or 0)) - x0)
        parts.append(
            f'<rect x="{x0:.1f}" y="{y:.0f}" width="{w:.1f}" height="{h}" '
            f'rx="3" fill="{color}" fill-opacity="0.30" stroke="{color}">'
            f'<title>{_esc(item_id)}</title></rect>'
        )
        parts.append(
            f'<text x="{x0 + 3:.1f}" y="{y + h - 3:.0f}" fill="{color}">'
            f'{_esc(_item_label(it))}</text>'
        )
        # SFX peak marker.
        if kind == "sfx" and it.get("derived_peak_ms") is not None:
            px = x_of(it["derived_peak_ms"])
            parts.append(
                f'<line x1="{px:.1f}" y1="{y - 2:.0f}" x2="{px:.1f}" '
                f'y2="{y + h + 2:.0f}" stroke="{color}" stroke-width="2"/>'
            )

    # --- Line-energy-peak markers (apex targets) ---
    for a in energy_anchors:
        ex = x_of(a.get("time_ms", 0))
        parts.append(
            f'<line x1="{ex:.1f}" y1="{_MARGIN_T - 8}" x2="{ex:.1f}" '
            f'y2="{lanes_bottom}" stroke="#d11" stroke-width="1.5" '
            f'stroke-dasharray="2 2"/>'
        )
        parts.append(
            f'<text x="{ex + 2:.1f}" y="{lanes_bottom - 4:.0f}" fill="#d11" '
            f'class="energy-peak">energy peak '
            f'{a.get("relative_ms", "?")}ms</text>'
        )

    # --- Issue markers ---
    for i in issues:
        if i.get("time_ms") is None:
            continue
        ix = x_of(i["time_ms"])
        parts.append(
            f'<circle cx="{ix:.1f}" cy="{_MARGIN_T - 4}" r="4" '
            f'fill="#d11"><title>{_esc(i.get("kind", ""))}</title></circle>'
        )

    # --- Warnings / issues panel ---
    panel_y = lanes_bottom + 24
    parts.append(
        f'<text x="16" y="{panel_y}" font-weight="bold" fill="#a55">'
        f'Notes &amp; issues</text>'
    )
    for n, line in enumerate(warn_lines):
        parts.append(
            f'<text x="16" y="{panel_y + 18 * (n + 1)}" fill="#a55">'
            f'• {_esc(line)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _item_label(it: dict) -> str:
    kind = it.get("kind")
    item_id = it.get("item_id", "")
    if kind == "music":
        return f"{item_id} ({it.get('role', '')})"
    if kind == "sfx":
        return f"{item_id} {it.get('description', '')[:24]}"
    if kind == "dialogue":
        return item_id
    return item_id


def _region_start(it: dict) -> int | None:
    if it.get("kind") == "dialogue":
        return it.get("start_ms")
    if it.get("kind") == "sfx":
        return it.get("derived_start_ms")
    return it.get("derived_start_ms")


def _region_duration(it: dict) -> int | None:
    if it.get("kind") == "dialogue":
        return it.get("duration_ms")
    if it.get("kind") == "sfx":
        return it.get("duration_ms")
    return it.get("derived_duration_ms")
