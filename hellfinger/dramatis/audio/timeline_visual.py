"""DAW-like SVG visualization of a timeline index. (Spec Section C)

Dependency-light: pure string building, no extra packages. Renders a
:class:`~dramatis.audio.timeline_index.TimelineIndex` as a horizontal,
multi-lane timeline — a time ruler, scene dividers, dialogue / SFX / music /
ambience lanes, anchor ticks (including the line ``energy_peak``), synthetic
clip ids, and shaded forbidden/caution regions from the review pass.

The output is a self-contained ``<svg>`` document (string). The tool layer
writes it to ``timeline/{chapter_id}/timeline.svg``.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from dramatis.audio.timeline_index import TimelineIndex

# Layout constants (px).
_MARGIN_LEFT = 110
_MARGIN_RIGHT = 24
_AXIS_H = 34
_LANE_H = 46
_LANE_GAP = 6
_FOOTER_H = 30
_MIN_CLIP_W = 3.0

# Lanes drawn top→bottom (kind → label).
_LANES: list[tuple[str, str]] = [
    ("dialogue", "Dialogue"),
    ("sfx", "SFX"),
    ("music", "Music"),
    ("ambience", "Ambience"),
]

_FILL = {
    "dialogue": "#3b82f6",
    "sfx": "#f59e0b",
    "music": "#8b5cf6",
    "ambience": "#10b981",
}
_REGION_FILL = {
    "foreground_dialogue": "rgba(59,130,246,0.10)",
    "dense_overlap": "rgba(239,68,68,0.16)",
    "music_tail": "rgba(139,92,246,0.12)",
}


def _nice_tick_ms(duration_ms: int) -> int:
    """Pick a round ruler interval giving ~8-12 ticks."""
    target = max(1, duration_ms // 10)
    for step in (100, 250, 500, 1000, 2000, 5000, 10_000, 30_000, 60_000):
        if step >= target:
            return step
    return 120_000


def _fmt_time(ms: int) -> str:
    s = ms / 1000.0
    if s < 60:
        return f"{s:.1f}s"
    return f"{int(s // 60)}:{int(s % 60):02d}"


def render_timeline_svg(
    index: TimelineIndex,
    *,
    width: int = 1280,
) -> str:
    """Render ``index`` to a standalone SVG document string.

    Never raises on degenerate input (zero duration, no clips) — it emits a
    minimal-but-valid SVG instead.
    """
    duration_ms = max(index.duration_ms, 1)
    plot_w = max(200, width - _MARGIN_LEFT - _MARGIN_RIGHT)
    px_per_ms = plot_w / duration_ms

    lanes_top = _AXIS_H
    height = (
        lanes_top
        + len(_LANES) * (_LANE_H + _LANE_GAP)
        + _FOOTER_H
    )

    def x_of(ms: int) -> float:
        return _MARGIN_LEFT + max(0, min(ms, duration_ms)) * px_per_ms

    lane_y: dict[str, int] = {}
    for i, (kind, _label) in enumerate(_LANES):
        lane_y[kind] = lanes_top + i * (_LANE_H + _LANE_GAP)

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="monospace" font-size="11">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#0f172a"/>')
    parts.append(
        f'<text x="8" y="16" fill="#e2e8f0" font-size="13">'
        f'Timeline · {escape(index.chapter_id)} · '
        f'{_fmt_time(index.duration_ms)} · {index.sample_rate} Hz</text>'
    )

    # Lane backgrounds + labels.
    for kind, label in _LANES:
        y = lane_y[kind]
        parts.append(
            f'<rect x="{_MARGIN_LEFT}" y="{y}" width="{plot_w}" '
            f'height="{_LANE_H}" fill="#1e293b" stroke="#334155"/>'
        )
        parts.append(
            f'<text x="8" y="{y + _LANE_H // 2 + 4}" fill="#94a3b8">'
            f'{escape(label)}</text>'
        )

    lanes_bottom = lanes_top + len(_LANES) * (_LANE_H + _LANE_GAP) - _LANE_GAP

    # Shaded regions (behind clips, spanning all lanes).
    for region in index.regions:
        x0 = x_of(region.start_ms)
        x1 = x_of(region.end_ms)
        w = max(_MIN_CLIP_W, x1 - x0)
        fill = _REGION_FILL.get(region.kind, "rgba(148,163,184,0.10)")
        parts.append(
            f'<rect x="{x0:.1f}" y="{lanes_top}" width="{w:.1f}" '
            f'height="{lanes_bottom - lanes_top}" fill="{fill}">'
            f'<title>{escape(region.kind)}: {escape(region.reason)}</title></rect>'
        )

    # Time ruler ticks + scene dividers.
    tick = _nice_tick_ms(duration_ms)
    t = 0
    while t <= index.duration_ms:
        x = x_of(t)
        parts.append(
            f'<line x1="{x:.1f}" y1="{lanes_top}" x2="{x:.1f}" '
            f'y2="{lanes_bottom}" stroke="#334155" stroke-width="0.5"/>'
        )
        parts.append(
            f'<text x="{x + 2:.1f}" y="{_AXIS_H - 4}" fill="#64748b">'
            f'{_fmt_time(t)}</text>'
        )
        t += tick

    for scene in index.scenes:
        x = x_of(scene.start_ms)
        parts.append(
            f'<line x1="{x:.1f}" y1="{lanes_top}" x2="{x:.1f}" '
            f'y2="{lanes_bottom}" stroke="#f8fafc" stroke-width="1" '
            f'stroke-dasharray="3 3"/>'
        )
        label = escape(scene.title or f"scene {scene.scene_idx}")
        parts.append(
            f'<text x="{x + 3:.1f}" y="{lanes_top + 11}" fill="#cbd5e1">'
            f'S{scene.scene_idx}·{label}</text>'
        )

    # Dialogue lane clips.
    for line in index.dialogue:
        _clip_rect(
            parts, x_of, lane_y["dialogue"],
            line.start_ms, line.end_ms, line.line_id,
            _FILL["dialogue"],
        )
        # Energy-peak tick.
        if line.energy_peak_ms is not None:
            ex = x_of(line.energy_peak_ms)
            ytop = lane_y["dialogue"]
            parts.append(
                f'<polygon points="{ex - 4:.1f},{ytop} {ex + 4:.1f},{ytop} '
                f'{ex:.1f},{ytop + 8}" fill="#fca5a5">'
                f'<title>energy_peak {line.line_id} @ {line.energy_peak_ms}ms'
                f'</title></polygon>'
            )

    # Soundscape lanes.
    for entry in index.soundscape:
        if entry.start_ms is None:
            continue
        end = entry.start_ms + max(entry.duration_ms, 0)
        _clip_rect(
            parts, x_of, lane_y.get(entry.kind, lane_y["sfx"]),
            entry.start_ms, end, entry.clip_id, _FILL.get(entry.kind, "#64748b"),
            subtitle=entry.category,
        )

    # Footer legend.
    fy = height - _FOOTER_H + 18
    legend_x = _MARGIN_LEFT
    for kind, label in _LANES:
        parts.append(
            f'<rect x="{legend_x}" y="{fy - 9}" width="10" height="10" '
            f'fill="{_FILL[kind]}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 14}" y="{fy}" fill="#94a3b8">{label}</text>'
        )
        legend_x += 90
    if index.warnings:
        parts.append(
            f'<text x="{legend_x + 20}" y="{fy}" fill="#fbbf24">'
            f'⚠ {len(index.warnings)} warning(s)</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _clip_rect(
    parts: list[str],
    x_of,
    lane_top: int,
    start_ms: int,
    end_ms: int,
    label: str,
    fill: str,
    *,
    subtitle: str = "",
) -> None:
    x0 = x_of(start_ms)
    x1 = x_of(end_ms)
    w = max(_MIN_CLIP_W, x1 - x0)
    y = lane_top + 12
    h = _LANE_H - 18
    parts.append(
        f'<rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{h}" rx="2" '
        f'fill="{fill}" fill-opacity="0.85" stroke="#0f172a" '
        f'stroke-width="0.5"><title>{escape(label)}'
        + (f" ({escape(subtitle)})" if subtitle else "")
        + f" @ {start_ms}-{end_ms}ms</title></rect>"
    )
    if w > 36:
        parts.append(
            f'<text x="{x0 + 3:.1f}" y="{y + 12}" fill="#0f172a" '
            f'font-size="9">{escape(label)}</text>'
        )


__all__ = ["render_timeline_svg"]
