"""Apply proposed patches through the REAL timeline tools and score them.

This is the deterministic environment GEPA optimizes against — no LLM here.
Given a scenario and a list of ``{tool, args}`` patches:

1. reset the workspace soundscape to the scenario's broken initial state,
2. apply each patch via the real ``make_*`` tool handlers (illegal/unsupported
   ones are rejected exactly as in production),
3. rebuild the derived index, re-run ``review_index``, measure peak-on-anchor
   accuracy,
4. return a ``(score, feedback)`` pair — the feedback prose is what GEPA's
   reflection LM reads to mutate the policy instruction.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from dramatis.audio.soundscape import Soundscape, save_soundscape
from dramatis.audio.timeline_index import build_timeline_index
from dramatis.tools import timeline_ops as ops
from dramatis.tools.timeline_ops import review_index
from dramatis.workspace.manager import ProductionWorkspace

if TYPE_CHECKING:
    from optim.dataset import Scenario

CHAPTER = "ch01"
_UNRESOLVED_DIST = 99_999

# tool name -> (factory, input model, required arg keys the LM supplies)
_TOOLS = {
    "move_sfx": (ops.make_move_sfx, ops.MoveSfxInput),
    "align_sfx_to_anchor": (ops.make_align_sfx_to_anchor, ops.AlignSfxToAnchorInput),
    "set_timeline_item_gain": (ops.make_set_timeline_item_gain, ops.SetTimelineItemGainInput),
    "set_sfx_fade_out": (ops.make_set_sfx_fade_out, ops.SetSfxFadeOutInput),
    "adjust_music_duration_or_fades": (
        ops.make_adjust_music_duration_or_fades, ops.AdjustMusicInput),
    "adjust_ambience_fades": (ops.make_adjust_ambience_fades, ops.AdjustAmbienceFadesInput),
}


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------


def _compact_index(index: dict) -> dict:
    items = []
    for it in index.get("items", []):
        items.append({k: it.get(k) for k in (
            "item_id", "kind", "scene_idx", "movable", "boundary_abs_ms",
            "offset_ms", "derived_start_ms", "derived_peak_ms", "asset_peak_kind",
            "duration_ms", "tail_ms", "gain_db", "role",
        ) if it.get(k) is not None})
    anchors = [
        {"anchor_id": a["anchor_id"], "kind": a["kind"], "time_ms": a["time_ms"]}
        for a in index.get("anchors", [])
        if a["kind"] in ("line_energy_peak", "sfx_peak", "sfx_start",
                         "scene_start", "scene_end", "line_start", "line_end")
    ]
    return {"items": items, "anchors": anchors,
            "content_end_ms": index.get("content_end_ms"),
            "duration_ms": index.get("duration_ms")}


def _severity(report: dict) -> int:
    return sum(int(i.get("severity", 0)) for i in report.get("issues", []))


def _peak_dist(index: dict, sfx_id: str | None, anchor_id: str | None) -> int | None:
    if not sfx_id or not anchor_id:
        return None
    peak = next((it.get("derived_peak_ms") for it in index["items"]
                 if it["item_id"] == sfx_id), None)
    target = next((a["time_ms"] for a in index["anchors"]
                   if a["anchor_id"] == anchor_id), None)
    if peak is None or target is None:
        return _UNRESOLVED_DIST
    return abs(int(peak) - int(target))


# ---------------------------------------------------------------------------
# Reset / apply
# ---------------------------------------------------------------------------


def _reset(scenario: "Scenario") -> ProductionWorkspace:
    sc = Soundscape.model_validate(scenario.initial_soundscape)
    save_soundscape(scenario.ws_root, sc)
    return ProductionWorkspace.open(scenario.ws_root)


def _apply(ws: ProductionWorkspace, patches: list[dict]) -> list[str]:
    """Apply patches via the real handlers; return rejection messages."""
    rejections: list[str] = []
    for p in patches:
        if not isinstance(p, dict):
            rejections.append(f"patch is not an object: {p!r}")
            continue
        tool = p.get("tool")
        args = dict(p.get("args") or {})
        if tool not in _TOOLS:
            rejections.append(f"unknown/unsupported tool {tool!r}")
            continue
        factory, model = _TOOLS[tool]
        args["chapter_id"] = CHAPTER
        try:
            payload = model(**args)
        except Exception as exc:
            rejections.append(f"{tool}: bad args ({type(exc).__name__})")
            continue
        try:
            res = asyncio.run(factory(ws)(payload))
        except Exception as exc:  # pragma: no cover - defensive
            rejections.append(f"{tool}: handler raised {type(exc).__name__}")
            continue
        if res.error:
            rejections.append(f"{tool}: rejected — {res.error}")
    return rejections


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_scenario_baseline(scenario: "Scenario") -> None:
    """Build the initial index/issues and record baseline severity + peak dist."""
    ws = _reset(scenario)
    index = build_timeline_index(ws, CHAPTER)
    report = review_index(index)
    scenario.issues_json = json.dumps(report["issues"], indent=2)
    scenario.items_json = json.dumps(_compact_index(index))
    scenario.baseline_severity = _severity(report)
    scenario.baseline_peak_dist_ms = _peak_dist(
        index, scenario.target_sfx_id, scenario.target_anchor_id)


def score_scenario(scenario: "Scenario", patches: list[dict]) -> tuple[float, str]:
    """Apply patches, re-derive, and return (score in [0,1], feedback prose)."""
    ws = _reset(scenario)
    rejections = _apply(ws, patches)
    index = build_timeline_index(ws, CHAPTER)
    report = review_index(index)
    post_sev = _severity(report)
    post_dist = _peak_dist(index, scenario.target_sfx_id, scenario.target_anchor_id)

    # --- issue component ---
    base_sev = scenario.baseline_severity
    if base_sev > 0:
        issue = max(0.0, (base_sev - post_sev) / base_sev)
    else:
        issue = 1.0 - min(1.0, post_sev / 10.0)  # penalize introduced issues

    # --- peak component ---
    has_peak = scenario.target_anchor_id is not None and scenario.baseline_peak_dist_ms
    if has_peak:
        base_d = scenario.baseline_peak_dist_ms or 1
        if post_dist is not None and post_dist <= 50:
            peak = 1.0
        elif post_dist is None:
            peak = 0.0
        else:
            peak = max(0.0, min(1.0, (base_d - post_dist) / base_d))
        score = 0.5 * issue + 0.5 * peak
    else:
        peak = None
        score = issue

    score = max(0.0, min(1.0, score - 0.25 * len(rejections)))

    # --- feedback ---
    fb: list[str] = []
    if rejections:
        fb.append("Rejected/invalid patches (these never applied — do not emit them):")
        fb.extend(f"  - {r}" for r in rejections)
    else:
        fb.append("All patches were accepted.")
    if report["issues"]:
        fb.append(f"Remaining QA issues after your patches (severity sum {post_sev}, "
                  f"was {base_sev}):")
        for i in report["issues"]:
            fb.append(f"  - [{i['severity']}] {i['kind']} {i.get('item_id')}: "
                      f"{i['description']}")
    else:
        fb.append(f"No QA issues remain (severity {base_sev} -> 0).")
    if has_peak:
        fb.append(f"Headline SFX {scenario.target_sfx_id} peak distance to "
                  f"{scenario.target_anchor_id}: {scenario.baseline_peak_dist_ms} ms "
                  f"-> {post_dist} ms (0 is perfect; align_sfx_to_anchor with "
                  f"peak_kind='preferred' lands it exactly).")
    if not patches:
        fb.append("You proposed NO patches, so nothing improved.")
    fb.append("Reminder: only move_sfx/align_sfx_to_anchor change SFX timing "
              "(offset only); music/ambience/dialogue are never moved; reduce loud "
              "beds with set_timeline_item_gain; trim ringing tails with "
              "set_sfx_fade_out. Prefer align_sfx_to_anchor over guessing offsets.")
    return round(score, 4), "\n".join(fb)
