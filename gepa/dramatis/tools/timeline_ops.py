"""Timeline Surgeon tools — an agent-facing DAW surgery layer.

Small, safe, *mechanical* repairs to an existing soundscape, driven by a
derived read-model (``timeline_index.json``). The invariants:

- ``timeline_index.json`` is derived/read-only; canonical state stays in
  ``soundscape/{chapter_id}/soundscape.json``.
- Synthetic IDs (``sfx:{s}:{i}`` …) resolve back to canonical scene/list
  addresses; nothing here invents a durable ``clip_id``/``start_ms``.
- SFX move/align mutate ``offset_ms`` ONLY — alignment uses the
  offset-relative-to-boundary formula, never an absolute start.
- Music/ambience are NOT repositioned (no positional knob exists); only
  gain/fades/duration are adjustable.
- Gain is the one universal mutation across SFX/music/ambience.
- Dialogue is read-only. Unsupported tool×kind combinations reject
  clearly — never a silent no-op, never an invented field.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dramatis.assets.library import AssetLibrary
from dramatis.audio.asset_timing import analyze_asset_timing_file
from dramatis.audio.soundscape import (
    Soundscape,
    SoundscapeScene,
    load_soundscape,
    save_soundscape,
)
from dramatis.audio.timeline_index import (
    build_timeline_index,
    compute_aligned_offset,
    parse_item_id,
    resolve_anchor_abs_ms,
)
from dramatis.audio.timeline_visual import render_timeline_svg
from dramatis.core.errors import PathSandboxError
from dramatis.core.models import ToolCallResult
from dramatis.runtime.registry import ToolRegistry
from dramatis.tools.qa import _validate_path_component
from dramatis.workspace.manager import ProductionWorkspace

logger = logging.getLogger(__name__)

GAIN_MIN_DB = -48.0
GAIN_MAX_DB = 6.0

# QA thresholds.
_END_GRACE_MS = 250
_DIALOGUE_OVERLAP_MS = 400
_FOREGROUND_GAIN_DB = -6.0
_TAIL_BLEED_MS = 50
_CLUSTER_WINDOW_MS = 1000
_CLUSTER_MAX = 4
_MUSIC_LOUD_DB = -10.0
_AMBIENCE_LOUD_DB = -12.0


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------


class BuildTimelineIndexInput(BaseModel):
    """Build the derived, read-only timeline index for a chapter."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    include_asset_timing: bool = Field(
        default=True,
        description="Decode each SFX asset for peak/duration landmarks.",
    )
    include_line_energy_peaks: bool = Field(
        default=True,
        description="Compute a speech-band energy peak anchor per dialogue line.",
    )
    scene_gap_sec: float = Field(
        default=1.5, ge=0.0, le=30.0,
        description="Scene gap used by the mix (must match for accurate boundaries).",
    )
    line_gap_ms: int = Field(
        default=0, ge=0, le=5000,
        description="Line gap used by the mix.",
    )
    trim_silence: bool = Field(
        default=False, description="Whether the mix trimmed per-stem silence.",
    )


class AnalyzeAssetTimingInput(BaseModel):
    """Analyze an asset's waveform timing landmarks (peak/attack/tail/rms)."""

    asset_id_or_path: str = Field(
        description="An asset_id from the library, or a workspace-relative path.",
    )
    category_hint: str | None = Field(
        default=None,
        description=(
            "Optional category hint to pick the preferred peak — e.g. 'laugh' "
            "/ 'shriek' (high band) vs 'boom' / 'impact' (broad)."
        ),
    )


class RenderTimelineVisualInput(BaseModel):
    """Render an SVG visualization of the derived timeline."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    timeline_index_path: str | None = Field(
        default=None,
        description="Workspace-relative index path. Omit to use/build the default.",
    )
    issues_path: str | None = Field(
        default=None,
        description="Optional workspace-relative review JSON to overlay as issues.",
    )


class SetTimelineItemGainInput(BaseModel):
    """Set absolute gain (dB) on an SFX, music, or ambience item."""

    chapter_id: str = Field(description="Chapter identifier")
    item_id: str = Field(
        description="Synthetic id: sfx:{s}:{i}, music:{s}:{i}, or ambience:{s}:{i}.",
    )
    gain_db: float = Field(description=f"Gain in dB ({GAIN_MIN_DB}..{GAIN_MAX_DB}).")


class MoveSfxInput(BaseModel):
    """Nudge an SFX in time by adjusting its offset_ms (SFX only)."""

    chapter_id: str = Field(description="Chapter identifier")
    sfx_id: str = Field(description="Synthetic SFX id (sfx:{scene}:{index}).")
    delta_ms: int = Field(description="Milliseconds to add to offset_ms (may be negative).")


class AlignSfxToAnchorInput(BaseModel):
    """Land an SFX asset's peak on a target anchor by setting offset_ms."""

    chapter_id: str = Field(description="Chapter identifier")
    sfx_id: str = Field(description="Synthetic SFX id (sfx:{scene}:{index}).")
    target_anchor_id: str = Field(
        description="Anchor id from the index (e.g. line_energy_peak:s001_l002_dialogue).",
    )
    peak_kind: Literal["preferred", "high_band", "broad_abs"] = Field(
        default="preferred",
        description="Which asset peak to align (preferred uses the category rule).",
    )
    offset_ms: int = Field(
        default=0,
        description="Land the peak this many ms relative to the anchor (negative = before).",
    )


class SetSfxFadeOutInput(BaseModel):
    """Set an SFX fade-out duration (SFX only)."""

    chapter_id: str = Field(description="Chapter identifier")
    sfx_id: str = Field(description="Synthetic SFX id (sfx:{scene}:{index}).")
    fade_out_ms: int = Field(ge=0, le=60000, description="Fade-out duration in ms.")


class AdjustMusicInput(BaseModel):
    """Adjust a music cue's duration and/or fades (music is NOT moved)."""

    chapter_id: str = Field(description="Chapter identifier")
    music_id: str = Field(description="Synthetic music id (music:{scene}:{index}).")
    duration_ms: int | None = Field(
        default=None, ge=0, description="Playback duration in ms (0=natural).",
    )
    fade_in_ms: int | None = Field(
        default=None, ge=0, description="Fade-in duration in ms.",
    )
    fade_out_ms: int | None = Field(
        default=None, ge=0, description="Fade-out duration in ms.",
    )


class AdjustAmbienceFadesInput(BaseModel):
    """Adjust an ambience layer's fades (ambience is NOT moved)."""

    chapter_id: str = Field(description="Chapter identifier")
    ambience_id: str = Field(description="Synthetic ambience id (ambience:{scene}:{index}).")
    fade_in_ms: int | None = Field(default=None, ge=0, description="Fade-in duration in ms.")
    fade_out_ms: int | None = Field(default=None, ge=0, description="Fade-out duration in ms.")


class ReviewTimelineTimingInput(BaseModel):
    """Deterministic timeline-state QA (no audio proof-listening)."""

    chapter_id: str = Field(description="Chapter identifier")
    timeline_index_path: str | None = Field(
        default=None,
        description="Workspace-relative index path. Omit to use/build the default.",
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _err(msg: str) -> ToolCallResult:
    return ToolCallResult(tool_call_id="", concise="", error=msg)


def _ok(concise: str, rich: str | None = None) -> ToolCallResult:
    return ToolCallResult(tool_call_id="", concise=concise, rich=rich)


def _timeline_dir(ws: ProductionWorkspace, chapter_id: str) -> Path:
    """Sandbox-checked timeline artifact dir (root/timeline/{chapter_id})."""
    return ws.sandbox_check(ws.root / "timeline" / chapter_id, "timeline")


def _guard_soundscape(
    ws: ProductionWorkspace, chapter_id: str,
) -> tuple[Soundscape | None, ToolCallResult | None]:
    """Validate chapter id + sandbox + load soundscape (mirrors soundscape.py)."""
    err = _validate_path_component(chapter_id, "chapter_id")
    if err:
        return None, _err(err)
    try:
        ws.sandbox_check(ws.root / "soundscape" / chapter_id, "soundscape")
    except PathSandboxError:
        return None, _err(f"Invalid chapter_id: {chapter_id!r}")
    soundscape = load_soundscape(ws.root, chapter_id)
    if soundscape is None:
        return None, _err(
            f"No soundscape found for {chapter_id!r}; nothing to patch.",
        )
    return soundscape, None


def _find_scene(soundscape: Soundscape, scene_idx: int) -> SoundscapeScene | None:
    return next((s for s in soundscape.scenes if s.scene_idx == scene_idx), None)


def _parse_expect(
    item_id: str, allowed: set[str],
) -> tuple[tuple | None, ToolCallResult | None]:
    """Parse a synthetic id and reject kinds outside ``allowed`` clearly."""
    try:
        parsed = parse_item_id(item_id)
    except ValueError as exc:
        return None, _err(str(exc))
    if parsed[0] not in allowed:
        return None, _err(
            f"{item_id!r} is a {parsed[0]} item; this operation supports only "
            f"{sorted(allowed)}. (Music/ambience are not movable; dialogue is "
            f"read-only.)",
        )
    return parsed, None


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(path))
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _load_or_build_index(
    ws: ProductionWorkspace, chapter_id: str, index_path: str | None,
) -> tuple[dict | None, ToolCallResult | None]:
    """Load an index from a workspace path, else default file, else build it."""
    if index_path:
        try:
            path = ws.resolve_path(index_path)
        except PathSandboxError:
            return None, _err(f"Index path escapes workspace: {index_path!r}")
        if not path.exists():
            return None, _err(f"Timeline index not found at {index_path!r}.")
        return json.loads(path.read_text(encoding="utf-8")), None
    default = ws.root / "timeline" / chapter_id / "timeline_index.json"
    if default.exists():
        return json.loads(default.read_text(encoding="utf-8")), None
    return build_timeline_index(ws, chapter_id), None


# ---------------------------------------------------------------------------
# Deterministic state QA (pure)
# ---------------------------------------------------------------------------


def review_index(index: dict) -> dict:
    """Find obvious timeline-state issues; return structured patch suggestions.

    Pure function over an index dict — no audio proof-listening, no Gemini.
    """
    items = index.get("items", [])
    content_end = int(index.get("content_end_ms") or index.get("duration_ms") or 0)
    dialogue = [
        (it["start_ms"], it["end_ms"], it["item_id"])
        for it in items
        if it.get("kind") == "dialogue" and it.get("start_ms") is not None
    ]
    sfx_items = [it for it in items if it.get("kind") == "sfx"]
    issues: list[dict] = []

    def add(severity, item_id, kind, time_ms, description, patch=None):
        issues.append({
            "severity": severity, "item_id": item_id, "kind": kind,
            "time_ms": time_ms, "description": description,
            "suggested_patch": patch,
        })

    for it in sfx_items:
        iid = it["item_id"]
        start = it.get("derived_start_ms")
        warns = [w.lower() for w in it.get("warnings", [])]
        if start is None:
            add(7, iid, "sfx_unresolved_boundary", None,
                "SFX boundary could not be resolved; it will be dropped at "
                "render. Fix the trigger/anchor via the sound_designer tools.")
            continue
        dur = it.get("duration_ms") or 0
        end = start + dur

        if start < 0:
            add(7, iid, "sfx_starts_before_zero", start,
                f"Derived start {start} ms is before the chapter start.",
                {"tool": "move_sfx", "args": {"sfx_id": iid, "delta_ms": -start}})
        if content_end and start >= content_end:
            add(6, iid, "sfx_after_chapter_end", start,
                f"Derived start {start} ms is after the last dialogue "
                f"({content_end} ms).",
                {"tool": "move_sfx", "args": {"sfx_id": iid,
                                              "delta_ms": content_end - start}})
        elif content_end and end > content_end + _END_GRACE_MS:
            add(4, iid, "sfx_extends_past_chapter_end", end,
                f"SFX ends at {end} ms, past the last dialogue ({content_end} ms).",
                {"tool": "set_sfx_fade_out", "args": {"sfx_id": iid,
                                                      "fade_out_ms": 400}})

        overlap = max(
            (min(end, de) - max(start, ds) for ds, de, _ in dialogue),
            default=0,
        )
        if overlap > _DIALOGUE_OVERLAP_MS and it.get("gain_db", -99) >= _FOREGROUND_GAIN_DB:
            add(5, iid, "sfx_overlaps_dialogue", start,
                f"SFX overlaps dialogue by {overlap} ms at a foreground level "
                f"({it.get('gain_db')} dB).",
                {"tool": "set_timeline_item_gain",
                 "args": {"item_id": iid, "gain_db": -12.0}})

        tail = it.get("tail_ms")
        next_starts = [ds for ds, _, _ in dialogue if ds > start]
        if tail is not None and next_starts:
            next_start = min(next_starts)
            if tail > next_start + _TAIL_BLEED_MS:
                add(5, iid, "sfx_tail_overlaps_dialogue", tail,
                    f"SFX tail rings to {tail} ms, past the next line start "
                    f"({next_start} ms).",
                    {"tool": "set_sfx_fade_out",
                     "args": {"sfx_id": iid, "fade_out_ms": max(200, next_start - start)}})

        if any("high" in w and "fall" in w for w in warns) or (
            it.get("asset_peak_kind") == "broad_abs"
            and any("high_band" in w for w in warns)
        ):
            add(4, iid, "sfx_high_band_unavailable", it.get("derived_peak_ms"),
                "High-pitched SFX is using the broad peak because no high-band "
                "peak was available — alignment may target the wrong moment.")
        if it.get("asset_peak_ms") is None:
            add(3, iid, "sfx_missing_asset_timing", start,
                "No asset peak/duration metadata — resolve the asset or rebuild "
                "the index with include_asset_timing=true.")

    # Too many SFX clustered in a small window.
    starts = sorted(it["derived_start_ms"] for it in sfx_items
                    if it.get("derived_start_ms") is not None)
    for i, s0 in enumerate(starts):
        window = [s for s in starts[i:] if s - s0 <= _CLUSTER_WINDOW_MS]
        if len(window) > _CLUSTER_MAX:
            add(4, None, "sfx_cluster", s0,
                f"{len(window)} SFX start within {_CLUSTER_WINDOW_MS} ms around "
                f"{s0} ms — likely a pile-up.")
            break

    for it in items:
        gain = it.get("gain_db")
        if gain is None:
            continue
        if it.get("kind") == "music" and gain > _MUSIC_LOUD_DB:
            add(3, it["item_id"], "music_gain_loud", it.get("derived_start_ms"),
                f"Music gain {gain} dB is loud for an under-dialogue "
                f"bed (expected ≤ {_MUSIC_LOUD_DB} dB).",
                {"tool": "set_timeline_item_gain",
                 "args": {"item_id": it["item_id"], "gain_db": -22.0}})
        if it.get("kind") == "ambience" and gain > _AMBIENCE_LOUD_DB:
            add(3, it["item_id"], "ambience_gain_loud", it.get("derived_start_ms"),
                f"Ambience gain {gain} dB is loud (expected ≤ "
                f"{_AMBIENCE_LOUD_DB} dB).",
                {"tool": "set_timeline_item_gain",
                 "args": {"item_id": it["item_id"], "gain_db": -18.0}})

    by_sev: dict[int, int] = {}
    for issue in issues:
        by_sev[issue["severity"]] = by_sev.get(issue["severity"], 0) + 1
    summary = {
        "issue_count": len(issues),
        "max_severity": max((i["severity"] for i in issues), default=0),
        "by_severity": by_sev,
        "sfx_count": len(sfx_items),
        "chapter_id": index.get("chapter_id"),
    }
    return {"issues": issues, "summary": summary}


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


def make_build_timeline_index(ws: ProductionWorkspace):
    async def build_timeline_index_tool(
        params: BuildTimelineIndexInput,
    ) -> ToolCallResult:
        err = _validate_path_component(params.chapter_id, "chapter_id")
        if err:
            return _err(err)
        try:
            ws.sandbox_check(ws.root / "stems" / params.chapter_id, "stems")
            timeline_dir = _timeline_dir(ws, params.chapter_id)
        except PathSandboxError:
            return _err(f"Invalid chapter_id: {params.chapter_id!r}")

        try:
            index = build_timeline_index(
                ws, params.chapter_id,
                include_asset_timing=params.include_asset_timing,
                include_line_energy_peaks=params.include_line_energy_peaks,
                scene_gap_sec=params.scene_gap_sec,
                line_gap_ms=params.line_gap_ms,
                trim_silence=params.trim_silence,
            )
        except Exception as exc:
            logger.exception("build_timeline_index failed for %s", params.chapter_id)
            return _err(f"Failed to build timeline index: {exc}")

        out_path = timeline_dir / "timeline_index.json"
        _write_json_atomic(out_path, index)

        items = index["items"]
        kinds = [it["kind"] for it in items]
        warning_count = len(index.get("warnings", [])) + sum(
            len(it.get("warnings", [])) for it in items
        )
        summary = {
            "path": str(out_path.relative_to(ws.root)),
            "duration_ms": index["duration_ms"],
            "line_count": kinds.count("dialogue"),
            "scene_count": len(index.get("scenes", [])),
            "sfx_count": kinds.count("sfx"),
            "music_count": kinds.count("music"),
            "ambience_count": kinds.count("ambience"),
            "anchor_count": len(index.get("anchors", [])),
            "warning_count": warning_count,
        }
        return _ok(
            concise=(
                f"Built timeline index → {summary['path']} "
                f"({summary['sfx_count']} sfx, {summary['music_count']} music, "
                f"{summary['ambience_count']} ambience, {summary['line_count']} "
                f"lines, {summary['anchor_count']} anchors, "
                f"{warning_count} warning(s))"
            ),
            rich=json.dumps(summary, indent=2),
        )

    return build_timeline_index_tool


def make_analyze_asset_timing(ws: ProductionWorkspace):
    async def analyze_asset_timing(
        params: AnalyzeAssetTimingInput,
    ) -> ToolCallResult:
        asset_lib = AssetLibrary(ws.root)
        try:
            path = asset_lib.resolve_path(params.asset_id_or_path)
            meta = asset_lib.get(params.asset_id_or_path)
        finally:
            asset_lib.close()

        if path is None:
            try:
                candidate = ws.resolve_path(params.asset_id_or_path)
            except PathSandboxError:
                return _err(
                    f"{params.asset_id_or_path!r} is not a known asset_id and "
                    f"is not a workspace-relative path.",
                )
            if not candidate.exists():
                return _err(
                    f"Asset not found: {params.asset_id_or_path!r} (no such "
                    f"asset_id, and no file at that path).",
                )
            path, meta = candidate, None

        try:
            timing = analyze_asset_timing_file(
                path, category_hint=params.category_hint, asset_meta=meta,
            )
        except Exception as exc:
            return _err(f"Failed to analyze asset timing: {exc}")

        concise = (
            f"{timing.duration_ms}ms · broad_peak {timing.broad_peak_ms}ms · "
            f"high_band {timing.high_band_peak_ms}ms · preferred "
            f"{timing.preferred_peak_ms}ms ({timing.preferred_peak_kind})"
        )
        return _ok(concise=concise, rich=json.dumps(timing.model_dump(), indent=2))

    return analyze_asset_timing


def make_render_timeline_visual(ws: ProductionWorkspace):
    async def render_timeline_visual(
        params: RenderTimelineVisualInput,
    ) -> ToolCallResult:
        err = _validate_path_component(params.chapter_id, "chapter_id")
        if err:
            return _err(err)
        try:
            timeline_dir = _timeline_dir(ws, params.chapter_id)
        except PathSandboxError:
            return _err(f"Invalid chapter_id: {params.chapter_id!r}")

        index, ierr = _load_or_build_index(
            ws, params.chapter_id, params.timeline_index_path,
        )
        if ierr:
            return ierr

        issues = None
        if params.issues_path:
            try:
                ipath = ws.resolve_path(params.issues_path)
            except PathSandboxError:
                return _err(f"Issues path escapes workspace: {params.issues_path!r}")
            if ipath.exists():
                data = json.loads(ipath.read_text(encoding="utf-8"))
                issues = data.get("issues") if isinstance(data, dict) else data

        svg = render_timeline_svg(index, issues=issues)
        out_path = timeline_dir / "timeline.svg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(svg, encoding="utf-8")
        return _ok(
            concise=f"Wrote timeline visual → {out_path.relative_to(ws.root)}",
            rich=f"SVG: {out_path.relative_to(ws.root)} ({len(svg)} bytes)",
        )

    return render_timeline_visual


def make_set_timeline_item_gain(ws: ProductionWorkspace):
    async def set_timeline_item_gain(
        params: SetTimelineItemGainInput,
    ) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        if not (GAIN_MIN_DB <= params.gain_db <= GAIN_MAX_DB):
            return _err(
                f"gain_db {params.gain_db} out of range "
                f"[{GAIN_MIN_DB}, {GAIN_MAX_DB}] dB.",
            )
        try:
            kind, scene_idx, idx = parse_item_id(params.item_id)
        except ValueError as exc:
            return _err(str(exc))
        if kind == "dialogue":
            return _err(
                "Dialogue is read-only; gain is not adjustable on dialogue:* "
                "items via Timeline Surgeon.",
            )
        scene = _find_scene(soundscape, scene_idx)
        if scene is None:
            return _err(
                f"Scene {scene_idx} not found for {params.item_id!r}.",
            )

        if kind == "sfx":
            if not 0 <= idx < len(scene.sfx):
                return _err(
                    f"SFX index {idx} out of range (scene has {len(scene.sfx)}).",
                )
            old = scene.sfx[idx].gain_db
            scene.sfx[idx].gain_db = params.gain_db
        elif kind == "music":
            cues = scene.resolved_music_cues()
            if not 0 <= idx < len(cues):
                return _err(
                    f"music index {idx} out of range (scene has {len(cues)}).",
                )
            scene.music_cues = list(cues)
            old = scene.music_cues[idx].gain_db
            scene.music_cues[idx].gain_db = params.gain_db
            if idx == 0:
                scene.music = scene.music_cues[0]
        else:  # ambience
            layers = scene.resolved_ambience_layers()
            if not 0 <= idx < len(layers):
                return _err(
                    f"ambience index {idx} out of range (scene has {len(layers)}).",
                )
            scene.ambience_layers = list(layers)
            old = scene.ambience_layers[idx].gain_db
            scene.ambience_layers[idx].gain_db = params.gain_db
            if idx == 0:
                scene.ambience = scene.ambience_layers[0]

        save_soundscape(ws.root, soundscape)
        return _ok(
            concise=f"{params.item_id}: gain {old} → {params.gain_db} dB",
            rich=json.dumps({
                "item_id": params.item_id, "old_gain_db": old,
                "new_gain_db": params.gain_db,
            }),
        )

    return set_timeline_item_gain


def make_move_sfx(ws: ProductionWorkspace):
    async def move_sfx(params: MoveSfxInput) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        parsed, perr = _parse_expect(params.sfx_id, {"sfx"})
        if perr:
            return perr
        _, scene_idx, idx = parsed
        scene = _find_scene(soundscape, scene_idx)
        if scene is None or not 0 <= idx < len(scene.sfx):
            return _err(f"Cannot resolve {params.sfx_id!r} to a canonical SFX entry.")

        old = scene.sfx[idx].offset_ms
        new = old + params.delta_ms
        scene.sfx[idx].offset_ms = new
        save_soundscape(ws.root, soundscape)
        return _ok(
            concise=(
                f"Moved {params.sfx_id}: offset {old} → {new} ms "
                f"(Δ{params.delta_ms:+d}). Rebuild the index to refresh timing."
            ),
            rich=json.dumps({
                "sfx_id": params.sfx_id, "old_offset_ms": old,
                "new_offset_ms": new, "delta_ms": params.delta_ms,
                "rebuild_recommended": True,
            }),
        )

    return move_sfx


def make_align_sfx_to_anchor(ws: ProductionWorkspace):
    async def align_sfx_to_anchor(
        params: AlignSfxToAnchorInput,
    ) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        parsed, perr = _parse_expect(params.sfx_id, {"sfx"})
        if perr:
            return perr
        _, scene_idx, idx = parsed
        scene = _find_scene(soundscape, scene_idx)
        if scene is None or not 0 <= idx < len(scene.sfx):
            return _err(f"Cannot resolve {params.sfx_id!r} to a canonical SFX entry.")
        sfx = scene.sfx[idx]
        if not sfx.asset_id:
            return _err(
                f"{params.sfx_id} has no asset_id; cannot measure an asset peak "
                f"to align. Assign an asset first.",
            )

        try:
            index = build_timeline_index(
                ws, params.chapter_id,
                include_asset_timing=True, include_line_energy_peaks=True,
            )
        except Exception as exc:
            logger.exception("align: index build failed for %s", params.chapter_id)
            return _err(f"Failed to derive timeline for alignment: {exc}")

        item = next(
            (it for it in index["items"] if it["item_id"] == params.sfx_id), None,
        )
        if item is None or item.get("boundary_abs_ms") is None:
            return _err(
                f"Could not resolve a scene/line boundary for {params.sfx_id}; "
                f"cannot align reliably. Check the SFX trigger/anchor.",
            )
        boundary = int(item["boundary_abs_ms"])

        target_abs = resolve_anchor_abs_ms(index, params.target_anchor_id)
        if target_abs is None:
            return _err(
                f"Unknown target anchor {params.target_anchor_id!r}. Build the "
                f"timeline index and choose an anchor_id it lists.",
            )

        asset_lib = AssetLibrary(ws.root)
        try:
            path = asset_lib.resolve_path(sfx.asset_id)
            meta = asset_lib.get(sfx.asset_id)
        finally:
            asset_lib.close()
        if path is None:
            return _err(
                f"SFX asset {sfx.asset_id!r} is not resolvable on disk; cannot "
                f"measure a peak.",
            )
        timing = analyze_asset_timing_file(
            path, category_hint=sfx.description, asset_meta=meta,
        )

        warnings: list[str] = []
        if params.peak_kind == "high_band":
            if timing.high_band_peak_ms is not None:
                chosen, chosen_kind = timing.high_band_peak_ms, "high_band"
            else:
                chosen, chosen_kind = timing.broad_peak_ms, "broad_abs"
                warnings.append(
                    "requested high_band peak unavailable; aligned on broad peak.",
                )
        elif params.peak_kind == "broad_abs":
            chosen, chosen_kind = timing.broad_peak_ms, "broad_abs"
        else:
            chosen, chosen_kind = timing.preferred_peak_ms, timing.preferred_peak_kind
            # Surface the category-driven high_band→broad downgrade for THIS
            # call, so the agent isn't left thinking it got the high-band peak.
            for w in timing.warnings:
                if "high" in w.lower() and "fall" in w.lower():
                    warnings.append(w)

        target_anchor = next(
            (a for a in index["anchors"] if a["anchor_id"] == params.target_anchor_id),
            None,
        )
        if (
            target_anchor is not None
            and target_anchor.get("scene_idx") is not None
            and target_anchor["scene_idx"] != scene_idx
        ):
            warnings.append(
                f"target anchor is in scene {target_anchor['scene_idx']} but the "
                f"SFX is in scene {scene_idx}; the offset reaches across scenes.",
            )

        new_offset = compute_aligned_offset(
            target_anchor_abs_ms=target_abs,
            boundary_abs_ms=boundary,
            chosen_asset_peak_ms=chosen,
            requested_offset_ms=params.offset_ms,
        )
        old_offset = sfx.offset_ms
        sfx.offset_ms = new_offset
        save_soundscape(ws.root, soundscape)

        expected_start = boundary + new_offset
        payload = {
            "sfx_id": params.sfx_id,
            "target_anchor_id": params.target_anchor_id,
            "old_offset_ms": old_offset,
            "new_offset_ms": new_offset,
            "delta_ms": new_offset - old_offset,
            "boundary_abs_ms": boundary,
            "target_anchor_abs_ms": target_abs,
            "requested_offset_ms": params.offset_ms,
            "chosen_asset_peak_ms": chosen,
            "chosen_peak_kind": chosen_kind,
            "expected_new_start_ms": expected_start,
            "expected_new_peak_ms": expected_start + chosen,
            "warnings": warnings,
        }
        return _ok(
            concise=(
                f"Aligned {params.sfx_id} → {params.target_anchor_id}: offset "
                f"{old_offset} → {new_offset} ms; peak lands at "
                f"{payload['expected_new_peak_ms']} ms ({chosen_kind})."
            ),
            rich=json.dumps(payload, indent=2),
        )

    return align_sfx_to_anchor


def make_set_sfx_fade_out(ws: ProductionWorkspace):
    async def set_sfx_fade_out(params: SetSfxFadeOutInput) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        parsed, perr = _parse_expect(params.sfx_id, {"sfx"})
        if perr:
            return perr
        _, scene_idx, idx = parsed
        scene = _find_scene(soundscape, scene_idx)
        if scene is None or not 0 <= idx < len(scene.sfx):
            return _err(f"Cannot resolve {params.sfx_id!r} to a canonical SFX entry.")
        old = scene.sfx[idx].fade_out_ms
        scene.sfx[idx].fade_out_ms = params.fade_out_ms
        save_soundscape(ws.root, soundscape)
        return _ok(
            concise=f"{params.sfx_id}: fade_out {old} → {params.fade_out_ms} ms",
        )

    return set_sfx_fade_out


def make_adjust_music_duration_or_fades(ws: ProductionWorkspace):
    async def adjust_music_duration_or_fades(
        params: AdjustMusicInput,
    ) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        parsed, perr = _parse_expect(params.music_id, {"music"})
        if perr:
            return perr
        if (
            params.duration_ms is None
            and params.fade_in_ms is None
            and params.fade_out_ms is None
        ):
            return _err(
                "Nothing to change: provide at least one of duration_ms, "
                "fade_in_ms, fade_out_ms.",
            )
        _, scene_idx, idx = parsed
        scene = _find_scene(soundscape, scene_idx)
        if scene is None:
            return _err(f"Scene {scene_idx} not found for {params.music_id!r}.")
        cues = scene.resolved_music_cues()
        if not 0 <= idx < len(cues):
            return _err(f"music index {idx} out of range (scene has {len(cues)}).")
        scene.music_cues = list(cues)
        cue = scene.music_cues[idx]
        changed: list[str] = []
        if params.duration_ms is not None:
            cue.duration_ms = params.duration_ms
            changed.append(f"duration_ms={params.duration_ms}")
        if params.fade_in_ms is not None:
            cue.fade_in_ms = params.fade_in_ms
            changed.append(f"fade_in_ms={params.fade_in_ms}")
        if params.fade_out_ms is not None:
            cue.fade_out_ms = params.fade_out_ms
            changed.append(f"fade_out_ms={params.fade_out_ms}")
        if idx == 0:
            scene.music = scene.music_cues[0]
        save_soundscape(ws.root, soundscape)
        return _ok(
            concise=f"{params.music_id}: {', '.join(changed)} (music not moved)",
        )

    return adjust_music_duration_or_fades


def make_adjust_ambience_fades(ws: ProductionWorkspace):
    async def adjust_ambience_fades(
        params: AdjustAmbienceFadesInput,
    ) -> ToolCallResult:
        soundscape, err = _guard_soundscape(ws, params.chapter_id)
        if err:
            return err
        parsed, perr = _parse_expect(params.ambience_id, {"ambience"})
        if perr:
            return perr
        if params.fade_in_ms is None and params.fade_out_ms is None:
            return _err(
                "Nothing to change: provide fade_in_ms and/or fade_out_ms.",
            )
        _, scene_idx, idx = parsed
        scene = _find_scene(soundscape, scene_idx)
        if scene is None:
            return _err(f"Scene {scene_idx} not found for {params.ambience_id!r}.")
        layers = scene.resolved_ambience_layers()
        if not 0 <= idx < len(layers):
            return _err(
                f"ambience index {idx} out of range (scene has {len(layers)}).",
            )
        scene.ambience_layers = list(layers)
        layer = scene.ambience_layers[idx]
        changed: list[str] = []
        if params.fade_in_ms is not None:
            layer.fade_in_ms = params.fade_in_ms
            changed.append(f"fade_in_ms={params.fade_in_ms}")
        if params.fade_out_ms is not None:
            layer.fade_out_ms = params.fade_out_ms
            changed.append(f"fade_out_ms={params.fade_out_ms}")
        if idx == 0:
            scene.ambience = scene.ambience_layers[0]
        save_soundscape(ws.root, soundscape)
        return _ok(
            concise=f"{params.ambience_id}: {', '.join(changed)} (ambience not moved)",
        )

    return adjust_ambience_fades


def make_review_timeline_timing(ws: ProductionWorkspace):
    async def review_timeline_timing(
        params: ReviewTimelineTimingInput,
    ) -> ToolCallResult:
        err = _validate_path_component(params.chapter_id, "chapter_id")
        if err:
            return _err(err)
        index, ierr = _load_or_build_index(
            ws, params.chapter_id, params.timeline_index_path,
        )
        if ierr:
            return ierr
        report = review_index(index)
        s = report["summary"]
        return _ok(
            concise=(
                f"{s['issue_count']} timeline issue(s) "
                f"(max severity {s['max_severity']}) for {params.chapter_id}."
            ),
            rich=json.dumps(report, indent=2),
        )

    return review_timeline_timing


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register_timeline_tools(
    registry: ToolRegistry, ws: ProductionWorkspace,
) -> None:
    """Register Timeline Surgeon tools. All are cheap (no paid API calls)."""
    registry.register(
        "build_timeline_index",
        description=(
            "Build the derived, read-only timeline index (timeline/{chapter}/"
            "timeline_index.json): synthetic IDs, derived SFX timing, and "
            "scene/line/energy/sfx anchors. Read this before any timeline edit."
        ),
        input_model=BuildTimelineIndexInput,
        handler=make_build_timeline_index(ws),
    )
    registry.register(
        "analyze_asset_timing",
        description=(
            "Analyze an audio asset's timing landmarks (duration, broad peak, "
            "high-band peak, attack/tail, RMS, preferred peak). High-pitched "
            "assets prefer the high-band peak; impacts prefer the broad peak."
        ),
        input_model=AnalyzeAssetTimingInput,
        handler=make_analyze_asset_timing(ws),
        parallel_safe=True,
    )
    registry.register(
        "render_timeline_visual",
        description=(
            "Render an SVG visualization of the derived timeline (scenes, "
            "dialogue, SFX clips, music/ambience beds, anchors, issues) to "
            "timeline/{chapter}/timeline.svg."
        ),
        input_model=RenderTimelineVisualInput,
        handler=make_render_timeline_visual(ws),
    )
    registry.register(
        "set_timeline_item_gain",
        description=(
            "Set absolute gain (dB) on an SFX, music, or ambience item. The one "
            "universal mutation. Dialogue is read-only and rejected."
        ),
        input_model=SetTimelineItemGainInput,
        handler=make_set_timeline_item_gain(ws),
    )
    registry.register(
        "move_sfx",
        description=(
            "Nudge an SFX in time by adjusting its offset_ms (offset += delta_ms). "
            "SFX only — music/ambience/dialogue are rejected. Rebuild the index "
            "afterwards to refresh derived timing."
        ),
        input_model=MoveSfxInput,
        handler=make_move_sfx(ws),
    )
    registry.register(
        "align_sfx_to_anchor",
        description=(
            "Land an SFX asset's peak on a target anchor by setting offset_ms "
            "(offset = target + requested_offset - asset_peak - boundary). SFX "
            "only. Never writes an absolute start_ms."
        ),
        input_model=AlignSfxToAnchorInput,
        handler=make_align_sfx_to_anchor(ws),
    )
    registry.register(
        "set_sfx_fade_out",
        description="Set an SFX fade-out duration (ms). SFX only.",
        input_model=SetSfxFadeOutInput,
        handler=make_set_sfx_fade_out(ws),
    )
    registry.register(
        "adjust_music_duration_or_fades",
        description=(
            "Adjust a music cue's duration_ms / fade_in_ms / fade_out_ms. Music "
            "is NOT repositioned in v1 — larger placement changes go back to the "
            "sound_designer."
        ),
        input_model=AdjustMusicInput,
        handler=make_adjust_music_duration_or_fades(ws),
    )
    registry.register(
        "adjust_ambience_fades",
        description=(
            "Adjust an ambience layer's fade_in_ms / fade_out_ms. Ambience is a "
            "continuous bed and is NOT repositioned in v1."
        ),
        input_model=AdjustAmbienceFadesInput,
        handler=make_adjust_ambience_fades(ws),
    )
    registry.register(
        "review_timeline_timing",
        description=(
            "Deterministic timeline-state QA from the derived index (negative "
            "starts, SFX past chapter end, dialogue overlaps, tail bleed, SFX "
            "clusters, missing/weak asset peaks, loud beds). Returns structured "
            "issues with suggested patches. Not audio proof-listening — use "
            "review_chapter_mix only when explicitly needed."
        ),
        input_model=ReviewTimelineTimingInput,
        handler=make_review_timeline_timing(ws),
        parallel_safe=True,
    )
