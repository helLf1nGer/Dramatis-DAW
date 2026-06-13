"""Native typed tools for the Timeline Surgeon. (Spec Section D)

Agent-facing control surface over a chapter's timeline: build the derived
read-model, analyze asset timing, render a DAW-like SVG, and apply small,
deterministic, reversible patch operations (align / move / trim / gain).

The wall (real data model — see ``docs/TIMELINE_SURGEON.md``): there is no
"clip" entity and no per-entry absolute ``start_ms`` in durable state. SFX are
positioned by ``offset_ms`` relative to a trigger boundary; music position is
derived from ``role`` + scene boundaries; ambience is a continuous bed. So the
patch tools are **per-kind and field-aware** (the matrix below), they mutate
the live ``scene.sfx[i]`` / ``scene.music_cues[i]`` / ``scene.ambience_layers[i]``
on ``soundscape.json`` (the source of truth), and then rebuild the derived
``timeline_index.json`` + ``timeline.svg``.

| op       | sfx                  | music                  | ambience      | dialogue |
|----------|----------------------|------------------------|---------------|----------|
| set_gain | gain_db              | gain_db                | gain_db       | reject   |
| align    | offset_ms            | reject                 | reject        | reject   |
| move     | offset_ms (clamped)  | reject                 | reject        | reject   |
| trim     | fade_out_ms only     | duration_ms + fade_out | fades only    | reject   |

NOTE (spec divergence): ``dramatis/core/fs.py`` / ``atomic_write_text`` do not
exist in this tree; we use the repo's inline temp-file + ``os.replace`` pattern
(as in ``save_soundscape`` / ``write_manifest``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from dramatis.assets.library import AssetLibrary
from dramatis.audio.asset_timing import AssetTiming, analyze_asset_timing
from dramatis.audio.inventory import StemInventory
from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXEntry,
    Soundscape,
    load_soundscape,
    save_soundscape,
)
from dramatis.audio.timeline import AudioClip, _resolve_sfx_position
from dramatis.audio.timeline_index import (
    TimelineIndex,
    build_timeline_index,
    resolve_anchor,
)
from dramatis.audio.timeline_visual import render_timeline_svg
from dramatis.core.errors import PathSandboxError
from dramatis.core.models import ToolCallResult
from dramatis.runtime.registry import ToolRegistry
from dramatis.workspace.manager import ProductionWorkspace

logger = logging.getLogger(__name__)

_GAIN_MIN_DB = -48.0
_GAIN_MAX_DB = 6.0
_ALIGNMENTS = ("asset_start_to_anchor", "asset_peak_to_anchor", "asset_end_to_anchor")


# ---------------------------------------------------------------------------
# Local helpers (module-private, matching the per-module convention)
# ---------------------------------------------------------------------------


def _validate_path_component(value: str, field_name: str) -> str | None:
    """Reject path separators and traversal in user-supplied path components."""
    if "/" in value or "\\" in value or ".." in value:
        return f"Invalid {field_name}: {value!r}"
    return None


def _atomic_write_text(path: Path, data: str) -> None:
    """Atomic text write via temp file + os.replace (repo convention).

    The temp name is unique per write (pid + uuid) so two concurrent
    parallel_safe builds of the same chapter cannot share — and clobber — one
    another's ``.tmp`` file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        tmp_path.write_text(data, encoding="utf-8")
        os.replace(str(tmp_path), str(path))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _err(msg: str) -> ToolCallResult:
    return ToolCallResult(tool_call_id="", concise="", error=msg)


class TimelineIdError(ValueError):
    """Raised when a synthetic clip id cannot be resolved to a live entry."""


def resolve_timeline_id(
    soundscape: Soundscape, clip_id: str,
) -> tuple[str, int, int, SFXEntry | MusicLayer | AmbienceLayer]:
    """Parse ``kind:scene_idx:index`` → (kind, scene_idx, index, live entry).

    Returns the LIVE entry object on the ``SoundscapeScene`` list field
    (``scene.sfx[i]`` / ``scene.music_cues[i]`` / ``scene.ambience_layers[i]``)
    so mutating it and saving reaches what the renderer reads. For legacy-only
    scenes (singular ``music``/``ambience`` set, list empty), the legacy value
    is lifted into the list field first. Raises :class:`TimelineIdError` with a
    clear message on any malformed/out-of-range/dialogue id.
    """
    parts = clip_id.split(":")
    if len(parts) != 3:
        raise TimelineIdError(
            f"malformed clip_id {clip_id!r}; expected 'kind:scene_idx:index'",
        )
    kind, scene_s, index_s = parts
    if kind not in ("sfx", "music", "ambience", "dialogue"):
        raise TimelineIdError(
            f"unknown kind {kind!r} in {clip_id!r} "
            "(expected sfx|music|ambience|dialogue)",
        )
    try:
        scene_idx = int(scene_s)
        index = int(index_s)
    except ValueError as exc:
        raise TimelineIdError(
            f"non-integer scene/index in {clip_id!r}",
        ) from exc

    scene = next((s for s in soundscape.scenes if s.scene_idx == scene_idx), None)
    if scene is None:
        raise TimelineIdError(f"scene {scene_idx} not found in soundscape")

    if kind == "dialogue":
        raise TimelineIdError(
            "dialogue lines are sequential stem concatenation, not soundscape "
            "entries — they cannot be patched",
        )

    if kind == "sfx":
        entries: list = scene.sfx
    elif kind == "music":
        if not scene.music_cues and scene.music is not None:
            scene.music_cues = [scene.music]  # lift legacy so mutation persists
        entries = scene.music_cues
    else:  # ambience
        if not scene.ambience_layers and scene.ambience is not None:
            scene.ambience_layers = [scene.ambience]
        entries = scene.ambience_layers

    if index < 0 or index >= len(entries):
        raise TimelineIdError(
            f"{kind} index {index} out of range for scene {scene_idx} "
            f"(has {len(entries)} {kind} entries)",
        )
    return kind, scene_idx, index, entries[index]


def _reconstruct_dialogue_clips(
    index: TimelineIndex, ws_root: Path,
) -> list[AudioClip]:
    """Rebuild renderer dialogue clips from the index (no re-decode)."""
    return [
        AudioClip(
            source_path=ws_root / line.path,
            start_ms=line.start_ms,
            duration_ms=max(0, line.end_ms - line.start_ms),
        )
        for line in index.dialogue
    ]


def _scene_boundaries(index: TimelineIndex) -> dict[str, tuple[int, int]]:
    return {sb.scene_key: (sb.start_ms, sb.end_ms) for sb in index.scenes}


async def _build_index(ws: ProductionWorkspace, chapter_id: str,
                       *, include_asset_timing: bool = True) -> TimelineIndex:
    return await asyncio.to_thread(
        build_timeline_index, ws, chapter_id,
        include_asset_timing=include_asset_timing,
    )


def _persist_index(ws: ProductionWorkspace, chapter_id: str,
                   index: TimelineIndex) -> str:
    out = ws.root / "timeline" / chapter_id / "timeline_index.json"
    _atomic_write_text(out, index.model_dump_json(indent=2))
    return str(out.relative_to(ws.root))


def _persist_visual(ws: ProductionWorkspace, chapter_id: str,
                    index: TimelineIndex) -> str:
    out = ws.root / "timeline" / chapter_id / "timeline.svg"
    _atomic_write_text(out, render_timeline_svg(index))
    return str(out.relative_to(ws.root))


def _check_chapter(ws: ProductionWorkspace, chapter_id: str) -> str | None:
    """Validate chapter_id + sandbox the timeline dir. Returns error or None."""
    err = _validate_path_component(chapter_id, "chapter_id")
    if err:
        return err
    try:
        ws.sandbox_check(ws.root / "timeline" / chapter_id, "timeline")
    except PathSandboxError:
        return f"Invalid chapter_id: {chapter_id!r}"
    return None


# ---------------------------------------------------------------------------
# Tool 1 — build_timeline_index
# ---------------------------------------------------------------------------


class BuildTimelineIndexInput(BaseModel):
    """Build the derived, read-only timeline index for a chapter."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    include_asset_timing: bool = Field(
        default=True,
        description=(
            "Resolve per-asset timing (SFX/music durations, clip_peak "
            "anchors) by decoding asset files. Energy-peak line anchors are "
            "always computed regardless of this flag."
        ),
    )


def make_build_timeline_index(ws: ProductionWorkspace):
    async def build_timeline_index_tool(
        params: BuildTimelineIndexInput,
    ) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        try:
            index = await _build_index(
                ws, params.chapter_id,
                include_asset_timing=params.include_asset_timing,
            )
            rel = await asyncio.to_thread(
                _persist_index, ws, params.chapter_id, index,
            )
        except Exception as exc:  # noqa: BLE001 — surface as tool error
            logger.exception("build_timeline_index failed")
            return _err(f"build_timeline_index failed: {exc}")

        n_sfx = sum(1 for e in index.soundscape if e.kind == "sfx")
        n_music = sum(1 for e in index.soundscape if e.kind == "music")
        n_amb = sum(1 for e in index.soundscape if e.kind == "ambience")
        concise = (
            f"Indexed {params.chapter_id}: {len(index.dialogue)} lines, "
            f"{len(index.scenes)} scenes, {n_sfx} sfx / {n_music} music / "
            f"{n_amb} ambience, {len(index.anchors)} anchors, "
            f"{len(index.regions)} regions → {rel}"
        )
        if index.warnings:
            concise += f" ({len(index.warnings)} warning(s))"
        rich = (
            f"{concise}\n  duration: {index.duration_ms} ms @ "
            f"{index.sample_rate} Hz\n"
            + ("  warnings:\n" + "\n".join(
                f"    - {w}" for w in index.warnings) if index.warnings else "")
        )
        return ToolCallResult(tool_call_id="", concise=concise, rich=rich)

    return build_timeline_index_tool


# ---------------------------------------------------------------------------
# Tool 2 — analyze_asset_timing
# ---------------------------------------------------------------------------


class AnalyzeAssetTimingInput(BaseModel):
    """Analyze timing of a local asset (by library id or sandboxed path)."""

    asset_id_or_path: str = Field(
        description="Asset library id, or a workspace-relative audio path.",
    )
    peak_band: Literal["broadband", "high"] = Field(
        default="broadband",
        description=(
            "Which peak to highlight: 'broadband' (max abs amplitude) or "
            "'high' (high-frequency-band apex, for high-pitched events)."
        ),
    )


def _resolve_asset(ws: ProductionWorkspace, asset_id_or_path: str) -> Path | None:
    lib = AssetLibrary(ws.root)
    try:
        path = lib.resolve_path(asset_id_or_path)
    finally:
        lib.close()
    if path is not None:
        return path
    if ".." in asset_id_or_path or Path(asset_id_or_path).is_absolute():
        return None
    cand = (ws.root / asset_id_or_path).resolve()
    try:
        cand.relative_to(ws.root.resolve())
    except ValueError:
        return None
    return cand if cand.is_file() else None


def make_analyze_asset_timing(ws: ProductionWorkspace):
    async def analyze_asset_timing_tool(
        params: AnalyzeAssetTimingInput,
    ) -> ToolCallResult:
        path = _resolve_asset(ws, params.asset_id_or_path)
        if path is None:
            return _err(
                f"asset {params.asset_id_or_path!r} not found in the library "
                "or as a safe workspace-relative file",
            )
        try:
            timing = await analyze_asset_timing(path)
        except Exception as exc:  # noqa: BLE001
            return _err(f"asset timing analysis failed: {exc}")

        headline = timing.peak_ms
        band_note = ""
        if params.peak_band == "high":
            if timing.high_peak_ms is not None:
                headline = timing.high_peak_ms
            else:
                band_note = " (high-band unavailable; showing broadband peak)"
        concise = (
            f"{params.asset_id_or_path}: {timing.duration_ms} ms, "
            f"peak@{headline} ms{band_note}, attack {timing.attack_ms} ms, "
            f"{timing.channels}ch @ {timing.sample_rate} Hz, "
            f"{timing.rms_db:.1f} dBFS"
        )
        return ToolCallResult(
            tool_call_id="", concise=concise,
            rich=timing.model_dump_json(indent=2),
        )

    return analyze_asset_timing_tool


# ---------------------------------------------------------------------------
# Tool 3 — render_timeline_visual
# ---------------------------------------------------------------------------


class RenderTimelineVisualInput(BaseModel):
    """Render the DAW-like SVG for a chapter timeline."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")


def make_render_timeline_visual(ws: ProductionWorkspace):
    async def render_timeline_visual_tool(
        params: RenderTimelineVisualInput,
    ) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        try:
            index = await _build_index(ws, params.chapter_id)
            rel = await asyncio.to_thread(
                _persist_visual, ws, params.chapter_id, index,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("render_timeline_visual failed")
            return _err(f"render_timeline_visual failed: {exc}")
        return ToolCallResult(
            tool_call_id="",
            concise=f"Rendered timeline SVG → {rel}",
        )

    return render_timeline_visual_tool


# ---------------------------------------------------------------------------
# Patch helpers shared by align/move
# ---------------------------------------------------------------------------


def _sfx_boundary_abs(
    entry: SFXEntry, scene_idx: int, index: TimelineIndex, ws_root: Path,
    inventory: StemInventory,
) -> int | None:
    """Resolved start WITHOUT the offset term, via the renderer's own math.

    ``_resolve_sfx_position`` returns ``boundary_abs + offset_ms`` (threading
    ``parent_scene_idx`` exactly as the renderer does), so the boundary is that
    minus the current offset.
    """
    dialogue_clips = _reconstruct_dialogue_clips(index, ws_root)
    pos = _resolve_sfx_position(
        entry, dialogue_clips, inventory, _scene_boundaries(index),
        parent_scene_idx=scene_idx,
    )
    if pos is None:
        return None
    return pos - entry.offset_ms


async def _save_and_rebuild(
    ws: ProductionWorkspace, chapter_id: str, soundscape: Soundscape,
) -> TimelineIndex:
    """Persist soundscape.json, then rebuild + write index and visual."""
    await asyncio.to_thread(save_soundscape, ws.root, soundscape)
    index = await _build_index(ws, chapter_id)
    await asyncio.to_thread(_persist_index, ws, chapter_id, index)
    await asyncio.to_thread(_persist_visual, ws, chapter_id, index)
    return index


# ---------------------------------------------------------------------------
# Tool 4 — align_timeline_clip (SFX only)
# ---------------------------------------------------------------------------


class AlignTimelineClipInput(BaseModel):
    """Align an SFX asset's start/peak/end onto a timeline anchor."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    clip_id: str = Field(description="Synthetic id, e.g. 'sfx:0:1'. SFX only.")
    anchor_id: str = Field(
        description=(
            "Anchor id from the index, e.g. 'energy_peak:0:3', 'scene_start:1', "
            "'line_end:0:2'. A 'word:scene:line' id degrades to energy_peak."
        ),
    )
    alignment: Literal[
        "asset_start_to_anchor", "asset_peak_to_anchor", "asset_end_to_anchor",
    ] = Field(description="Which point of the asset lands on the anchor.")
    offset_ms: int = Field(
        default=0, description="Extra nudge added after alignment (±ms).",
    )
    peak_band: Literal["broadband", "high"] = Field(
        default="broadband",
        description="Peak band for asset_peak_to_anchor (high = high-pitched).",
    )


def make_align_timeline_clip(ws: ProductionWorkspace):
    async def align_timeline_clip(params: AlignTimelineClipInput) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        soundscape = load_soundscape(ws.root, params.chapter_id)
        if soundscape is None:
            return _err(f"no soundscape.json for chapter {params.chapter_id!r}")
        try:
            kind, scene_idx, _idx, entry = resolve_timeline_id(
                soundscape, params.clip_id,
            )
        except TimelineIdError as exc:
            return _err(str(exc))
        if kind != "sfx":
            return _err(
                f"align rejects {kind}: only SFX has a positional field "
                "(offset_ms). Music position is derived from role + scene "
                "boundaries; ambience is a continuous bed."
            )

        try:
            index = await _build_index(ws, params.chapter_id)
        except Exception as exc:  # noqa: BLE001
            return _err(f"could not build index: {exc}")

        warnings: list[str] = []
        anchor_id = params.anchor_id
        if anchor_id.startswith("word:"):
            anchor_id = "energy_peak:" + anchor_id[len("word:"):]
            warnings.append(
                "word-level timing does not exist in this pipeline; "
                "degraded to the energy_peak anchor",
            )
        target = resolve_anchor(index, anchor_id)
        if target is None:
            return _err(f"anchor {params.anchor_id!r} not found in the index")

        inventory = StemInventory(ws, params.chapter_id)
        boundary_abs = _sfx_boundary_abs(entry, scene_idx, index, ws.root, inventory)
        if boundary_abs is None:
            return _err(
                f"SFX trigger {entry.trigger!r} for {params.clip_id} did not "
                "resolve to a timeline position (unresolvable anchor/stem)",
            )

        asset_ref = 0
        if params.alignment in ("asset_peak_to_anchor", "asset_end_to_anchor"):
            asset_path = _resolve_asset(ws, entry.asset_id) if entry.asset_id else None
            if asset_path is None:
                return _err(
                    f"cannot align by {params.alignment}: SFX asset "
                    f"{entry.asset_id!r} is not resolvable for timing",
                )
            try:
                timing: AssetTiming = await analyze_asset_timing(asset_path)
            except Exception as exc:  # noqa: BLE001
                return _err(f"asset timing failed: {exc}")
            if params.alignment == "asset_end_to_anchor":
                asset_ref = timing.duration_ms
            else:
                asset_ref = timing.peak_ms
                if params.peak_band == "high":
                    if timing.high_peak_ms is not None:
                        asset_ref = timing.high_peak_ms
                    else:
                        warnings.append(
                            "high-band peak unavailable; used broadband peak",
                        )

        old_offset = entry.offset_ms
        resolved_old_start = boundary_abs + old_offset
        new_offset = target - asset_ref - boundary_abs + params.offset_ms
        resolved_new_start = boundary_abs + new_offset
        if resolved_new_start < 0:
            new_offset = -boundary_abs
            resolved_new_start = 0
            warnings.append(
                "resolved start would be < 0; clamped offset so start = 0",
            )
        new_offset = int(round(new_offset))
        entry.offset_ms = new_offset

        try:
            await _save_and_rebuild(ws, params.chapter_id, soundscape)
        except Exception as exc:  # noqa: BLE001
            return _err(f"failed to save/rebuild: {exc}")

        payload = {
            "clip_id": params.clip_id,
            "anchor_id": anchor_id,
            "alignment": params.alignment,
            "old_offset_ms": old_offset,
            "new_offset_ms": new_offset,
            "delta_ms": new_offset - old_offset,
            "resolved_old_start_ms": resolved_old_start,
            "resolved_new_start_ms": int(resolved_new_start),
            "target_anchor_ms": target,
            "warnings": warnings,
        }
        concise = (
            f"Aligned {params.clip_id} ({params.alignment}) → offset "
            f"{old_offset}→{new_offset} ms (Δ{new_offset - old_offset}); "
            f"start {resolved_old_start}→{int(resolved_new_start)} ms"
        )
        if warnings:
            concise += f" — {'; '.join(warnings)}"
        return ToolCallResult(
            tool_call_id="", concise=concise,
            rich=json.dumps(payload, indent=2),
        )

    return align_timeline_clip


# ---------------------------------------------------------------------------
# Tool 5 — move_timeline_clip (SFX only)
# ---------------------------------------------------------------------------


class MoveTimelineClipInput(BaseModel):
    """Nudge an SFX clip by ±delta_ms (mutates offset_ms)."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    clip_id: str = Field(description="Synthetic id, e.g. 'sfx:0:1'. SFX only.")
    delta_ms: int = Field(description="Signed shift applied to offset_ms.")


def make_move_timeline_clip(ws: ProductionWorkspace):
    async def move_timeline_clip(params: MoveTimelineClipInput) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        soundscape = load_soundscape(ws.root, params.chapter_id)
        if soundscape is None:
            return _err(f"no soundscape.json for chapter {params.chapter_id!r}")
        try:
            kind, scene_idx, _idx, entry = resolve_timeline_id(
                soundscape, params.clip_id,
            )
        except TimelineIdError as exc:
            return _err(str(exc))
        if kind != "sfx":
            return _err(
                f"move rejects {kind}: only SFX has a positional field "
                "(offset_ms). Music is role-derived; ambience is continuous."
            )

        try:
            index = await _build_index(ws, params.chapter_id)
        except Exception as exc:  # noqa: BLE001
            return _err(f"could not build index: {exc}")
        inventory = StemInventory(ws, params.chapter_id)
        boundary_abs = _sfx_boundary_abs(entry, scene_idx, index, ws.root, inventory)
        if boundary_abs is None:
            return _err(
                f"SFX trigger {entry.trigger!r} for {params.clip_id} did not "
                "resolve to a timeline position",
            )

        warnings: list[str] = []
        old_offset = entry.offset_ms
        new_offset = old_offset + params.delta_ms
        # Clamp the OFFSET against the boundary term so resolved start >= 0.
        if boundary_abs + new_offset < 0:
            new_offset = -boundary_abs
            warnings.append("clamped: resolved start would be < 0")
        entry.offset_ms = int(new_offset)

        try:
            await _save_and_rebuild(ws, params.chapter_id, soundscape)
        except Exception as exc:  # noqa: BLE001
            return _err(f"failed to save/rebuild: {exc}")

        payload = {
            "clip_id": params.clip_id,
            "old_offset_ms": old_offset,
            "new_offset_ms": entry.offset_ms,
            "delta_ms": entry.offset_ms - old_offset,
            "resolved_old_start_ms": boundary_abs + old_offset,
            "resolved_new_start_ms": boundary_abs + entry.offset_ms,
            "warnings": warnings,
        }
        concise = (
            f"Moved {params.clip_id}: offset {old_offset}→{entry.offset_ms} ms "
            f"(start {boundary_abs + old_offset}→"
            f"{boundary_abs + entry.offset_ms} ms)"
        )
        if warnings:
            concise += f" — {'; '.join(warnings)}"
        return ToolCallResult(
            tool_call_id="", concise=concise, rich=json.dumps(payload, indent=2),
        )

    return move_timeline_clip


# ---------------------------------------------------------------------------
# Tool 6 — trim_timeline_clip (field-aware per matrix)
# ---------------------------------------------------------------------------


class TrimTimelineClipInput(BaseModel):
    """Trim a clip — field-aware: music duration+fade, ambience/sfx fades."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    clip_id: str = Field(description="Synthetic id, e.g. 'music:0:0'.")
    start_trim_ms: int = Field(
        default=0, ge=0,
        description=(
            "Shorten a one-shot music cue's duration (music intro/rise/sting/"
            "button only). There is no source-offset front-skip, so this has "
            "the same effect as end_trim_ms — both subtract from total duration."
        ),
    )
    end_trim_ms: int = Field(
        default=0, ge=0,
        description="Shorten a one-shot music cue's duration (music only).",
    )
    fade_in_ms: int | None = Field(
        default=None, ge=0, description="New fade-in (music/ambience only).",
    )
    fade_out_ms: int | None = Field(
        default=None, ge=0, description="New fade-out (sfx/music/ambience).",
    )


def make_trim_timeline_clip(ws: ProductionWorkspace):
    async def trim_timeline_clip(params: TrimTimelineClipInput) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        soundscape = load_soundscape(ws.root, params.chapter_id)
        if soundscape is None:
            return _err(f"no soundscape.json for chapter {params.chapter_id!r}")
        try:
            kind, _scene_idx, _idx, entry = resolve_timeline_id(
                soundscape, params.clip_id,
            )
        except TimelineIdError as exc:
            return _err(str(exc))

        trim_requested = params.start_trim_ms > 0 or params.end_trim_ms > 0
        changes: list[str] = []
        if kind == "sfx":
            if trim_requested:
                return _err(
                    "SFXEntry has no duration_ms/source_offset/fade_in; only "
                    "fade_out_ms is adjustable (reject start/end trim)",
                )
            if params.fade_in_ms is not None:
                return _err("SFXEntry has no fade_in_ms; only fade_out_ms")
            if params.fade_out_ms is None:
                return _err("SFX trim: provide fade_out_ms (the only knob)")
            entry.fade_out_ms = params.fade_out_ms
            changes.append(f"fade_out_ms={params.fade_out_ms}")
        elif kind == "ambience":
            if trim_requested:
                return _err(
                    "ambience is a continuous bed spanning the scene; only "
                    "fades are adjustable (reject start/end trim)",
                )
            if params.fade_in_ms is None and params.fade_out_ms is None:
                return _err("ambience trim: provide fade_in_ms or fade_out_ms")
            if params.fade_in_ms is not None:
                entry.fade_in_ms = params.fade_in_ms
                changes.append(f"fade_in_ms={params.fade_in_ms}")
            if params.fade_out_ms is not None:
                entry.fade_out_ms = params.fade_out_ms
                changes.append(f"fade_out_ms={params.fade_out_ms}")
        elif kind == "music":
            # A bed's duration is derived (preroll + scene span), so a
            # duration trim on it is a no-op the renderer ignores — reject it.
            if trim_requested and entry.role == "bed":
                return _err(
                    "music bed duration is derived from the scene span + "
                    "preroll; it cannot be duration-trimmed. Adjust fades/gain, "
                    "or use a one-shot role (intro/rise/sting/button).",
                )
            # Only recompute duration when a trim was actually asked for —
            # leave the 0 sentinel ('use full file length') intact otherwise.
            if trim_requested:
                effective = entry.duration_ms
                if effective <= 0 and entry.asset_id:
                    asset_path = _resolve_asset(ws, entry.asset_id)
                    if asset_path is not None:
                        try:
                            timing = await analyze_asset_timing(asset_path)
                            effective = timing.duration_ms
                        except Exception:  # noqa: BLE001 — 0 if undecodable
                            effective = 0
                new_dur = max(
                    0, effective - params.start_trim_ms - params.end_trim_ms,
                )
                entry.duration_ms = new_dur
                changes.append(f"duration_ms={new_dur}")
            if params.fade_in_ms is not None:
                entry.fade_in_ms = params.fade_in_ms
                changes.append(f"fade_in_ms={params.fade_in_ms}")
            if params.fade_out_ms is not None:
                entry.fade_out_ms = params.fade_out_ms
                changes.append(f"fade_out_ms={params.fade_out_ms}")
            if not changes:
                return _err(
                    "music trim: provide a trim (start/end_trim_ms) or a fade",
                )
        else:  # dialogue — unreachable (resolver rejects), defensive
            return _err("dialogue lines cannot be trimmed")

        try:
            await _save_and_rebuild(ws, params.chapter_id, soundscape)
        except Exception as exc:  # noqa: BLE001
            return _err(f"failed to save/rebuild: {exc}")
        return ToolCallResult(
            tool_call_id="",
            concise=f"Trimmed {params.clip_id} ({kind}): {', '.join(changes)}",
        )

    return trim_timeline_clip


# ---------------------------------------------------------------------------
# Tool 7 — set_timeline_clip_gain (all kinds except dialogue)
# ---------------------------------------------------------------------------


class SetTimelineClipGainInput(BaseModel):
    """Set a clip's gain_db (sfx/music/ambience)."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")
    clip_id: str = Field(description="Synthetic id, e.g. 'sfx:0:1'.")
    gain_db: float = Field(description="New gain in dB (-48.0 .. +6.0).")


def make_set_timeline_clip_gain(ws: ProductionWorkspace):
    async def set_timeline_clip_gain(
        params: SetTimelineClipGainInput,
    ) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        if not (_GAIN_MIN_DB <= params.gain_db <= _GAIN_MAX_DB):
            return _err(
                f"gain_db {params.gain_db} out of range "
                f"[{_GAIN_MIN_DB}, {_GAIN_MAX_DB}]",
            )
        soundscape = load_soundscape(ws.root, params.chapter_id)
        if soundscape is None:
            return _err(f"no soundscape.json for chapter {params.chapter_id!r}")
        try:
            kind, _scene_idx, _idx, entry = resolve_timeline_id(
                soundscape, params.clip_id,
            )
        except TimelineIdError as exc:
            return _err(str(exc))
        # resolver already rejects dialogue; kind is sfx/music/ambience here.
        old_gain = entry.gain_db
        entry.gain_db = params.gain_db
        try:
            await _save_and_rebuild(ws, params.chapter_id, soundscape)
        except Exception as exc:  # noqa: BLE001
            return _err(f"failed to save/rebuild: {exc}")
        return ToolCallResult(
            tool_call_id="",
            concise=(
                f"Set {params.clip_id} ({kind}) gain "
                f"{old_gain:.1f}→{params.gain_db:.1f} dB"
            ),
        )

    return set_timeline_clip_gain


# ---------------------------------------------------------------------------
# Tool 8 — review_timeline_timing (deterministic verify primitive)
# ---------------------------------------------------------------------------


class ReviewTimelineTimingInput(BaseModel):
    """Deterministic timing QA computed from the timeline index."""

    chapter_id: str = Field(description="Chapter identifier (e.g. 'ch01')")


class TimingIssue(BaseModel):
    kind: str
    severity: str
    clip_id: str | None = None
    detail: str
    suggested_op: str | None = None


_LOUD_OVER_DIALOGUE_DB = -18.0


def _review(index: TimelineIndex, chapter_id: str) -> list[TimingIssue]:
    issues: list[TimingIssue] = []
    cid = chapter_id

    energy_anchor_ids = {
        a.anchor_id for a in index.anchors if a.kind == "energy_peak"
    }
    # The chapter's last spoken moment. Soundscape audio that dangles past it
    # is the meaningful "beyond chapter end" case — total duration_ms is itself
    # the max clip end, so comparing against it is a no-op. Music tails are
    # intentional, so they are exempt.
    narrative_end = max(
        (line.end_ms for line in index.dialogue), default=index.duration_ms,
    )

    def nearest_energy_peak(scene_idx: int) -> str | None:
        candidates = [
            a for a in index.anchors
            if a.kind == "energy_peak" and a.scene_idx == scene_idx
        ]
        return candidates[0].anchor_id if candidates else None

    for entry in index.soundscape:
        # Soundscape audio dangling past the last dialogue line. Music is
        # exempt (closing tails are intentional).
        if (
            entry.kind != "music"
            and entry.start_ms is not None and entry.duration_ms > 0
            and entry.start_ms + entry.duration_ms > narrative_end
        ):
            over = entry.start_ms + entry.duration_ms - narrative_end
            op = (
                f'move_timeline_clip("{cid}", "{entry.clip_id}", {-over})'
                if entry.kind == "sfx" else None
            )
            issues.append(TimingIssue(
                kind="clip_beyond_chapter_end", severity="high",
                clip_id=entry.clip_id,
                detail=(
                    f"{entry.clip_id} ends {over} ms after the last dialogue "
                    f"line ({narrative_end} ms)"
                ),
                suggested_op=op,
            ))

        # Loud SFX sitting over foreground dialogue.
        if entry.kind == "sfx" and entry.start_ms is not None:
            for line in index.dialogue:
                if line.start_ms <= entry.start_ms < line.end_ms:
                    if entry.gain_db > _LOUD_OVER_DIALOGUE_DB:
                        ep = f"energy_peak:{line.scene_idx}:{line.line_index}"
                        op = (
                            f'align_timeline_clip("{cid}", "{entry.clip_id}", '
                            f'"{ep}", "asset_peak_to_anchor")'
                            if ep in energy_anchor_ids else
                            f'set_timeline_clip_gain("{cid}", "{entry.clip_id}", '
                            f"{_LOUD_OVER_DIALOGUE_DB})"
                        )
                        issues.append(TimingIssue(
                            kind="sfx_over_foreground_dialogue", severity="medium",
                            clip_id=entry.clip_id,
                            detail=(
                                f"{entry.clip_id} ({entry.gain_db:.1f} dB) sits "
                                f"over dialogue {line.line_id}; align its peak "
                                "to the stressed syllable or reduce gain"
                            ),
                            suggested_op=op,
                        ))
                    break

        # Missing asset metadata.
        for w in entry.warnings:
            if "not found on disk" in w or "no asset_id" in w:
                issues.append(TimingIssue(
                    kind="missing_asset_timing", severity="medium",
                    clip_id=entry.clip_id, detail=f"{entry.clip_id}: {w}",
                ))

    # Dense-overlap windows.
    for region in index.regions:
        if region.kind == "dense_overlap":
            issues.append(TimingIssue(
                kind="dense_overlap", severity="medium",
                detail=(
                    f"{region.reason} during {region.start_ms}-{region.end_ms} ms"
                ),
            ))
        elif region.kind == "music_tail":
            crossing = [
                line for line in index.dialogue
                if region.start_ms < line.start_ms < region.end_ms
            ]
            if crossing:
                line = crossing[0]
                ep = nearest_energy_peak(line.scene_idx)
                issues.append(TimingIssue(
                    kind="music_tail_over_line_start", severity="low",
                    detail=(
                        f"{region.reason} tail crosses the start of "
                        f"{line.line_id} at {line.start_ms} ms"
                    ),
                    suggested_op=(
                        None if ep is None else
                        f"# consider trimming the music tail before {line.start_ms} ms"
                    ),
                ))
    return issues


def make_review_timeline_timing(ws: ProductionWorkspace):
    async def review_timeline_timing(
        params: ReviewTimelineTimingInput,
    ) -> ToolCallResult:
        err = _check_chapter(ws, params.chapter_id)
        if err:
            return _err(err)
        try:
            index = await _build_index(ws, params.chapter_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("review_timeline_timing failed")
            return _err(f"review_timeline_timing failed: {exc}")

        issues = _review(index, params.chapter_id)
        by_sev = {"high": 0, "medium": 0, "low": 0}
        for issue in issues:
            by_sev[issue.severity] = by_sev.get(issue.severity, 0) + 1

        if not issues:
            return ToolCallResult(
                tool_call_id="",
                concise=f"review {params.chapter_id}: no timing issues found",
            )
        concise = (
            f"review {params.chapter_id}: {len(issues)} issue(s) "
            f"({by_sev['high']} high / {by_sev['medium']} med / "
            f"{by_sev['low']} low)"
        )
        rich_lines = [concise, ""]
        for issue in issues:
            rich_lines.append(
                f"[{issue.severity}] {issue.kind}"
                + (f" · {issue.clip_id}" if issue.clip_id else "")
            )
            rich_lines.append(f"    {issue.detail}")
            if issue.suggested_op:
                rich_lines.append(f"    → {issue.suggested_op}")
        return ToolCallResult(
            tool_call_id="", concise=concise,
            rich="\n".join(rich_lines),
        )

    return review_timeline_timing


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register_timeline_tools(
    registry: ToolRegistry, ws: ProductionWorkspace,
) -> None:
    """Register the 8 Timeline Surgeon tools."""
    registry.register(
        "build_timeline_index",
        description=(
            "Build the derived, read-only timeline index for a chapter "
            "(dialogue lines, scene boundaries, soundscape placements, "
            "anchors, caution regions) and write timeline_index.json. "
            "Read-only derivation; run before inspecting or patching."
        ),
        input_model=BuildTimelineIndexInput,
        handler=make_build_timeline_index(ws),
        parallel_safe=True,
    )
    registry.register(
        "analyze_asset_timing",
        description=(
            "Analyze a local asset's timing (duration, broadband + high-band "
            "peak, attack, tail, rms). Resolves a library id or a sandboxed "
            "workspace-relative path. Read-only."
        ),
        input_model=AnalyzeAssetTimingInput,
        handler=make_analyze_asset_timing(ws),
        parallel_safe=True,
    )
    registry.register(
        "render_timeline_visual",
        description=(
            "Render the DAW-like SVG (timeline.svg) for a chapter from the "
            "current index. Writes an artifact tied to the chapter."
        ),
        input_model=RenderTimelineVisualInput,
        handler=make_render_timeline_visual(ws),
    )
    registry.register(
        "align_timeline_clip",
        description=(
            "SFX ONLY. Solve for the SFX offset_ms so its start/peak/end lands "
            "on a timeline anchor (e.g. align a laugh's peak to a line's "
            "energy_peak), then save soundscape.json and rebuild the index + "
            "visual. Prefer this over guessing offsets. Rejects music/"
            "ambience/dialogue."
        ),
        input_model=AlignTimelineClipInput,
        handler=make_align_timeline_clip(ws),
    )
    registry.register(
        "move_timeline_clip",
        description=(
            "SFX ONLY. Nudge a SFX clip by ±delta_ms (mutates offset_ms; "
            "clamps so the resolved start stays >= 0). Rejects music "
            "(role-derived), ambience (continuous bed), and dialogue."
        ),
        input_model=MoveTimelineClipInput,
        handler=make_move_timeline_clip(ws),
    )
    registry.register(
        "trim_timeline_clip",
        description=(
            "Field-aware trim: music → duration_ms (+ fade_out_ms); ambience → "
            "fades only; sfx → fade_out_ms only (start/end trim rejected — "
            "SFX has no duration/source offset). Rejects dialogue."
        ),
        input_model=TrimTimelineClipInput,
        handler=make_trim_timeline_clip(ws),
    )
    registry.register(
        "set_timeline_clip_gain",
        description=(
            "Set gain_db (-48..+6) on a sfx/music/ambience clip, then rebuild "
            "the index + visual. Rejects dialogue."
        ),
        input_model=SetTimelineClipGainInput,
        handler=make_set_timeline_clip_gain(ws),
    )
    registry.register(
        "review_timeline_timing",
        description=(
            "Deterministic timing QA from the index: SFX over foreground "
            "dialogue, clips past chapter end, dense overlaps, music tails "
            "crossing line starts, missing asset timing. Returns issues with "
            "concrete suggested patch ops. The surgeon's verify primitive."
        ),
        input_model=ReviewTimelineTimingInput,
        handler=make_review_timeline_timing(ws),
        parallel_safe=True,
    )


__all__ = [
    "TimelineIdError",
    "register_timeline_tools",
    "resolve_timeline_id",
]
