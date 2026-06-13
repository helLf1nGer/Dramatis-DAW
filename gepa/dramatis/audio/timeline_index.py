"""Derived, read-only timeline index for Timeline Surgeon.

``timeline_index.json`` is a *read model* rebuilt from canonical state —
never an editable source of truth. Canonical state stays in
``soundscape/{chapter_id}/soundscape.json``; this index merely derives,
for agent consumption:

- Synthetic, stable IDs that resolve back to canonical scene/list
  addresses (``sfx:{scene}:{i}``, ``music:{scene}:{i}``,
  ``ambience:{scene}:{i}``, ``dialogue:{line_id}``) plus a
  ``canonical_path`` resolver payload per item.
- SFX *absolute* timing derived with the SAME formula the renderer uses
  (``derived_start_ms = boundary_abs_ms(trigger, anchor, scene) +
  offset_ms``) — these absolutes live ONLY here, never in canonical state.
- Anchors (scene/line/line_energy_peak/sfx) so an asset peak can be
  landed on a target without guessing timestamps.

Heterogeneity is respected: music placement is derived from role + scene
boundaries and ambience is a continuous bed — neither carries a
positional knob, so both are marked ``movable: false``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dramatis.audio.timeline import (
    _SCENE_RE,
    _compute_rms_envelope,
    _compute_scene_boundaries,
    _load_clip_audio,
    _resolve_sfx_position,
)

if TYPE_CHECKING:
    from dramatis.assets.library import AssetLibrary
    from dramatis.audio.inventory import StemInventory
    from dramatis.audio.soundscape import MusicLayer, SFXEntry, Soundscape
    from dramatis.audio.timeline import AudioClip
    from dramatis.workspace.manager import ProductionWorkspace

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_LINE_ENERGY_WINDOW_MS = 25.0
_LINE_ENERGY_BAND = (300.0, 3800.0)


# ---------------------------------------------------------------------------
# Pure helpers (no IO) — used by the index builder, the QA tool, and align
# ---------------------------------------------------------------------------


def compute_aligned_offset(
    *,
    target_anchor_abs_ms: int,
    boundary_abs_ms: int,
    chosen_asset_peak_ms: int,
    requested_offset_ms: int = 0,
) -> int:
    """Offset that lands the chosen asset peak on the target anchor.

    The renderer computes ``derived_start = boundary + offset``; the peak
    then sits at ``derived_start + asset_peak``. Solving for the offset
    that puts the peak at ``target + requested_offset``::

        new_offset = target + requested_offset - asset_peak - boundary

    NB: this is offset-relative-to-boundary — it deliberately does NOT
    compute an absolute ``start_ms`` (there is no such canonical field).
    """
    return int(round(
        target_anchor_abs_ms
        + requested_offset_ms
        - chosen_asset_peak_ms
        - boundary_abs_ms,
    ))


def compute_sfx_boundary_abs_ms(
    sfx: "SFXEntry",
    dialogue_clips: list["AudioClip"],
    inventory: "StemInventory | None",
    scene_bounds: dict[str, tuple[int, int]],
    *,
    parent_scene_idx: int,
) -> int | None:
    """Absolute boundary (ms) the SFX is anchored to, excluding offset_ms.

    Reuses the renderer's ``_resolve_sfx_position`` (which returns
    ``boundary + offset``) and subtracts the offset, so the index and the
    mixer can never disagree about where an SFX lands.
    """
    pos = _resolve_sfx_position(
        sfx, dialogue_clips, inventory, scene_bounds,
        parent_scene_idx=parent_scene_idx,
    )
    if pos is None:
        return None
    return int(pos - sfx.offset_ms)


def parse_item_id(item_id: str) -> tuple[str, Any, int | None]:
    """Parse a synthetic item id into ``(kind, scene_idx_or_line_id, index)``.

    - ``sfx:2:0`` / ``music:1:3`` / ``ambience:0:1`` → ``(kind, scene_idx, index)``
    - ``dialogue:s001_l002_dialogue`` → ``("dialogue", line_id, None)``

    Raises ``ValueError`` on anything malformed (never silently accepts).
    """
    if ":" not in item_id:
        raise ValueError(f"Malformed item_id {item_id!r}: expected 'kind:...'")
    kind, _, rest = item_id.partition(":")
    if kind == "dialogue":
        if not rest:
            raise ValueError(f"Malformed dialogue id {item_id!r}: missing line_id")
        return ("dialogue", rest, None)
    if kind in ("sfx", "music", "ambience"):
        parts = rest.split(":")
        if len(parts) != 2:
            raise ValueError(
                f"Malformed {kind} id {item_id!r}: expected '{kind}:scene:index'",
            )
        try:
            return (kind, int(parts[0]), int(parts[1]))
        except ValueError as exc:
            raise ValueError(
                f"Malformed {kind} id {item_id!r}: scene/index must be integers",
            ) from exc
    raise ValueError(f"Unknown item kind in {item_id!r}")


def compute_line_energy_peak(
    audio_path: Path,
    *,
    source_offset_ms: int = 0,
    duration_ms: int | None = None,
) -> dict | None:
    """Speech-band energy peak of a dialogue stem (an energy/stress proxy).

    Returns ``{relative_ms, confidence, source}`` measured from the
    *rendered* clip start, or ``None`` if the stem can't be decoded / is
    silent. When the mixer trims silence it renders the clip starting at
    ``source_offset_ms`` into the file for ``duration_ms``; the search is
    restricted to that rendered window and ``relative_ms`` is measured from
    its start, so it matches where the audio actually lands on the timeline.

    This is NOT word-level alignment — it locates the loudest speech-band
    moment (e.g. the stressed "laughed" in "the giant laughed"), good
    enough to target an apex without claiming phoneme timing.
    """
    try:
        audio, sr = _load_clip_audio(audio_path, target_sr=None)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("line_energy_peak decode failed for %s: %s", audio_path, exc)
        return None
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    if mono.size == 0:
        return None

    source = "speech_band_rms"
    filtered: np.ndarray
    nyquist = sr / 2.0
    hi = min(_LINE_ENERGY_BAND[1], nyquist * 0.99)
    try:
        if hi <= _LINE_ENERGY_BAND[0]:
            raise ValueError("no usable speech band")
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            4, [_LINE_ENERGY_BAND[0], hi], btype="bandpass", fs=sr, output="sos",
        )
        filtered = sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)
    except Exception:
        filtered = mono.astype(np.float32)
        source = "energy_rms"

    window = max(1, int(sr * _LINE_ENERGY_WINDOW_MS / 1000.0))
    env = _compute_rms_envelope(filtered, window)
    if env.size == 0:
        return None

    # Restrict the search to the rendered window [offset, offset+duration)
    # so the peak position matches what the renderer actually plays.
    lo = max(0, int(source_offset_ms * sr / 1000.0))
    hi = env.size
    if duration_ms is not None and duration_ms > 0:
        hi = min(env.size, lo + int(duration_ms * sr / 1000.0))
    if hi <= lo:  # degenerate window — fall back to the whole envelope
        lo, hi = 0, env.size
    window_env = env[lo:hi]
    if window_env.size == 0:
        return None
    peak = float(np.max(window_env))
    if peak <= 0.0:
        return None
    # relative_ms is measured from the rendered clip start (window start).
    relative_ms = int(round(int(np.argmax(window_env)) * 1000.0 / sr))
    mean = float(np.mean(window_env))
    confidence = float(min(1.0, max(0.0, 1.0 - mean / peak)))
    return {
        "relative_ms": relative_ms,
        "confidence": round(confidence, 3),
        "source": source,
    }


def resolve_anchor_abs_ms(index: dict, anchor_id: str) -> int | None:
    """Look up an anchor's absolute time in a built index dict."""
    for anchor in index.get("anchors", []):
        if anchor.get("anchor_id") == anchor_id:
            return int(anchor["time_ms"])
    return None


# ---------------------------------------------------------------------------
# Derived placement for non-movable layers (display only)
# ---------------------------------------------------------------------------


def _music_region(
    cue: "MusicLayer", scene_start: int, scene_end: int, preroll: int,
) -> tuple[int, int]:
    """Replicate the renderer's role-based music placement (display only)."""
    scene_duration = scene_end - scene_start
    if cue.role == "bed":
        return scene_start - preroll, preroll + scene_duration
    if cue.role == "intro":
        return scene_start - preroll, cue.duration_ms
    if cue.role == "rise":
        return scene_start, cue.duration_ms
    # sting / button — anchored at scene end
    return scene_end, cue.duration_ms


# ---------------------------------------------------------------------------
# Index assembly
# ---------------------------------------------------------------------------


def assemble_index(
    chapter_id: str,
    soundscape: "Soundscape | None",
    dialogue_clips: list["AudioClip"],
    *,
    inventory: "StemInventory | None" = None,
    asset_lib: "AssetLibrary | None" = None,
    include_asset_timing: bool = True,
    include_line_energy_peaks: bool = True,
    prerolls: dict[int, int] | None = None,
    generated_with: dict | None = None,
) -> dict:
    """Assemble the derived index dict from already-loaded inputs."""
    from dramatis.audio.asset_timing import analyze_asset_timing_file

    prerolls = prerolls or {}
    scene_bounds = _compute_scene_boundaries(dialogue_clips)
    items: list[dict] = []
    anchors: list[dict] = []
    warnings: list[str] = []

    # --- Dialogue items + line anchors (the spoken content) ---
    content_end_ms = 0
    for clip in dialogue_clips:
        line_id = clip.source_path.stem
        m = _SCENE_RE.match(line_id)
        scene_idx = int(m.group(1)) - 1 if m else None
        dur = clip.duration_ms if clip.duration_ms > 0 else 0
        start_ms = clip.start_ms
        end_ms = start_ms + dur
        content_end_ms = max(content_end_ms, end_ms)
        items.append({
            "item_id": f"dialogue:{line_id}",
            "kind": "dialogue",
            "scene_idx": scene_idx,
            "line_id": line_id,
            "canonical_path": None,
            "movable": False,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": dur,
            "source_path": str(clip.source_path),
            "warnings": [],
        })
        anchors.append({
            "anchor_id": f"line_start:{line_id}", "kind": "line_start",
            "line_id": line_id, "scene_idx": scene_idx, "time_ms": start_ms,
        })
        anchors.append({
            "anchor_id": f"line_end:{line_id}", "kind": "line_end",
            "line_id": line_id, "scene_idx": scene_idx, "time_ms": end_ms,
        })
        if include_line_energy_peaks:
            peak = compute_line_energy_peak(
                clip.source_path,
                source_offset_ms=getattr(clip, "source_offset_ms", 0),
                duration_ms=dur or None,
            )
            if peak is not None:
                anchors.append({
                    "anchor_id": f"line_energy_peak:{line_id}",
                    "kind": "line_energy_peak",
                    "line_id": line_id,
                    "scene_idx": scene_idx,
                    "time_ms": start_ms + peak["relative_ms"],
                    "relative_ms": peak["relative_ms"],
                    "confidence": peak["confidence"],
                    "source": peak["source"],
                })

    # --- Scene boundary anchors + scene listing ---
    scenes: list[dict] = []
    sc_titles = {s.scene_idx: s.title for s in soundscape.scenes} if soundscape else {}
    for scene_key in sorted(scene_bounds):
        start_ms, end_ms = scene_bounds[scene_key]
        scene_idx = int(scene_key) - 1
        scenes.append({
            "scene_idx": scene_idx,
            "scene_key": scene_key,
            "title": sc_titles.get(scene_idx, ""),
            "start_ms": start_ms,
            "end_ms": end_ms,
        })
        anchors.append({
            "anchor_id": f"scene_start:{scene_idx}", "kind": "scene_start",
            "scene_idx": scene_idx, "time_ms": start_ms,
        })
        anchors.append({
            "anchor_id": f"scene_end:{scene_idx}", "kind": "scene_end",
            "scene_idx": scene_idx, "time_ms": end_ms,
        })

    total_end_ms = content_end_ms

    # --- Soundscape layers (ambience, music, sfx) ---
    if soundscape is None:
        warnings.append("No soundscape for chapter; index covers dialogue only.")
    else:
        for scene in soundscape.scenes:
            scene_key = str(scene.scene_idx + 1).zfill(3)
            bounds = scene_bounds.get(scene_key)
            preroll = prerolls.get(scene.scene_idx, 0)

            # Ambience — continuous bed, not movable.
            for li, layer in enumerate(scene.resolved_ambience_layers()):
                item_warn: list[str] = []
                if bounds is None:
                    item_warn.append(
                        f"scene {scene.scene_idx} has no dialogue boundary; "
                        "ambience region unknown",
                    )
                a_start = bounds[0] if bounds else None
                a_dur = (bounds[1] - bounds[0]) if bounds else None
                if not layer.asset_id:
                    item_warn.append("ambience layer has no asset_id")
                items.append({
                    "item_id": f"ambience:{scene.scene_idx}:{li}",
                    "kind": "ambience",
                    "scene_idx": scene.scene_idx,
                    "layer_index": li,
                    "canonical_path": (
                        f"soundscape.scenes[{scene.scene_idx}].ambience_layers[{li}]"
                    ),
                    "movable": False,
                    "asset_id": layer.asset_id,
                    "description": layer.description,
                    "derived_start_ms": a_start,
                    "derived_duration_ms": a_dur,
                    "gain_db": layer.gain_db,
                    "fade_in_ms": layer.fade_in_ms,
                    "fade_out_ms": layer.fade_out_ms,
                    "warnings": item_warn,
                })
                if a_start is not None and a_dur:
                    total_end_ms = max(total_end_ms, a_start + a_dur)

            # Music — derived from role + scene boundaries, not movable.
            for ci, cue in enumerate(scene.resolved_music_cues()):
                item_warn = []
                m_start: int | None = None
                m_dur: int | None = None
                if bounds is not None:
                    m_start, m_dur = _music_region(
                        cue, bounds[0], bounds[1], preroll,
                    )
                else:
                    item_warn.append(
                        f"scene {scene.scene_idx} has no dialogue boundary; "
                        "music region unknown",
                    )
                if not cue.asset_id:
                    item_warn.append("music cue has no asset_id")
                items.append({
                    "item_id": f"music:{scene.scene_idx}:{ci}",
                    "kind": "music",
                    "scene_idx": scene.scene_idx,
                    "cue_index": ci,
                    "canonical_path": (
                        f"soundscape.scenes[{scene.scene_idx}].music_cues[{ci}]"
                    ),
                    "movable": False,
                    "role": cue.role,
                    "asset_id": cue.asset_id,
                    "description": cue.description,
                    "derived_start_ms": m_start,
                    "derived_duration_ms": m_dur or None,
                    "duration_ms": cue.duration_ms,
                    "gain_db": cue.gain_db,
                    "fade_in_ms": cue.fade_in_ms,
                    "fade_out_ms": cue.fade_out_ms,
                    "warnings": item_warn,
                })
                if m_start is not None and m_dur:
                    total_end_ms = max(total_end_ms, m_start + m_dur)

            # SFX — derived absolute timing; movable via offset_ms only.
            for si, sfx in enumerate(scene.sfx):
                item = _build_sfx_item(
                    scene.scene_idx, si, sfx, dialogue_clips, inventory,
                    scene_bounds, asset_lib, include_asset_timing,
                    analyze_asset_timing_file,
                )
                items.append(item)
                if item["derived_start_ms"] is not None:
                    anchors.append({
                        "anchor_id": f"sfx_start:{scene.scene_idx}:{si}",
                        "kind": "sfx_start",
                        "scene_idx": scene.scene_idx, "sfx_index": si,
                        "time_ms": item["derived_start_ms"],
                    })
                    end = item["derived_start_ms"] + (item.get("duration_ms") or 0)
                    total_end_ms = max(total_end_ms, end)
                if item.get("derived_peak_ms") is not None:
                    anchors.append({
                        "anchor_id": f"sfx_peak:{scene.scene_idx}:{si}",
                        "kind": "sfx_peak",
                        "scene_idx": scene.scene_idx, "sfx_index": si,
                        "time_ms": item["derived_peak_ms"],
                    })

    return {
        "chapter_id": chapter_id,
        "schema_version": SCHEMA_VERSION,
        "read_only": True,
        "generated_with": generated_with or {},
        "duration_ms": total_end_ms,
        "content_end_ms": content_end_ms,
        "scenes": scenes,
        "items": items,
        "anchors": anchors,
        "warnings": warnings,
    }


def _build_sfx_item(
    scene_idx: int,
    sfx_index: int,
    sfx: "SFXEntry",
    dialogue_clips: list["AudioClip"],
    inventory: "StemInventory | None",
    scene_bounds: dict[str, tuple[int, int]],
    asset_lib: "AssetLibrary | None",
    include_asset_timing: bool,
    analyze_fn,
) -> dict:
    """Build one SFX index item with derived timing + asset peak."""
    warns: list[str] = []
    boundary = compute_sfx_boundary_abs_ms(
        sfx, dialogue_clips, inventory, scene_bounds,
        parent_scene_idx=scene_idx,
    )
    derived_start_ms = boundary + sfx.offset_ms if boundary is not None else None
    if boundary is None:
        warns.append(
            "could not resolve scene/line boundary; SFX timing is unknown",
        )

    asset_peak_ms: int | None = None
    asset_peak_kind: str | None = None
    asset_duration_ms: int | None = None
    asset_tail_ms: int | None = None
    derived_peak_ms: int | None = None

    if not sfx.asset_id:
        warns.append("SFX has no asset_id; asset timing/peak unknown")
    elif not include_asset_timing:
        warns.append("asset timing not computed (include_asset_timing=False)")
    elif asset_lib is None:
        warns.append("no asset library available; asset timing unknown")
    else:
        path = asset_lib.resolve_path(sfx.asset_id)
        if path is None:
            warns.append(
                f"SFX asset {sfx.asset_id!r} not resolvable on disk",
            )
        else:
            meta = asset_lib.get(sfx.asset_id)
            try:
                timing = analyze_fn(
                    path, category_hint=sfx.description, asset_meta=meta,
                )
            except Exception as exc:  # pragma: no cover - defensive
                warns.append(f"asset timing failed: {exc}")
                timing = None
            if timing is not None:
                asset_peak_ms = timing.preferred_peak_ms
                asset_peak_kind = timing.preferred_peak_kind
                asset_duration_ms = timing.duration_ms
                asset_tail_ms = timing.tail_ms
                # Surface the high-band fallback to the QA layer.
                for w in timing.warnings:
                    if "high" in w.lower() and "fall" in w.lower():
                        warns.append(w)
                if derived_start_ms is not None:
                    derived_peak_ms = derived_start_ms + asset_peak_ms

    return {
        "item_id": f"sfx:{scene_idx}:{sfx_index}",
        "kind": "sfx",
        "scene_idx": scene_idx,
        "sfx_index": sfx_index,
        "canonical_path": f"soundscape.scenes[{scene_idx}].sfx[{sfx_index}]",
        "movable": True,
        "trigger": sfx.trigger,
        "anchor": (
            {
                "scene_idx": sfx.anchor.scene_idx,
                "line_idx": sfx.anchor.line_idx,
                "line_type": sfx.anchor.line_type,
            }
            if sfx.anchor else None
        ),
        "asset_id": sfx.asset_id,
        "resolved_stem": sfx.resolved_stem,
        "description": sfx.description,
        "boundary_abs_ms": boundary,
        "offset_ms": sfx.offset_ms,
        "derived_start_ms": derived_start_ms,
        "duration_ms": asset_duration_ms,
        "asset_peak_ms": asset_peak_ms,
        "asset_peak_kind": asset_peak_kind,
        "derived_peak_ms": derived_peak_ms,
        "tail_ms": (
            derived_start_ms + asset_tail_ms
            if (derived_start_ms is not None and asset_tail_ms is not None)
            else None
        ),
        "gain_db": sfx.gain_db,
        "fade_out_ms": sfx.fade_out_ms,
        "warnings": warns,
    }


# ---------------------------------------------------------------------------
# IO wrapper — discover stems, replicate mixer placement, assemble
# ---------------------------------------------------------------------------


def build_timeline_index(
    ws: "ProductionWorkspace",
    chapter_id: str,
    *,
    include_asset_timing: bool = True,
    include_line_energy_peaks: bool = True,
    scene_gap_sec: float = 1.5,
    line_gap_ms: int = 0,
    trim_silence: bool = False,
) -> dict:
    """Build the derived index for a chapter, replicating the mixer exactly.

    Uses the same stem discovery + ``build_chapter_timeline`` parameters
    the mixer uses (defaults match ``MixChapterInput``) so derived scene/
    line boundaries — and therefore ``boundary_abs_ms`` — match the render.
    """
    from dramatis.assets.library import AssetLibrary
    from dramatis.audio.inventory import StemInventory
    from dramatis.audio.soundscape import load_soundscape
    from dramatis.audio.timeline import build_chapter_timeline, compute_music_prerolls
    from dramatis.tools.mixing import _discover_stems

    stems_dir = ws.root / "stems" / chapter_id
    stems = _discover_stems(ws, chapter_id, stems_dir)
    soundscape = load_soundscape(ws.root, chapter_id)

    asset_lib = AssetLibrary(ws.root)
    try:
        prerolls: dict[int, int] = {}
        if soundscape is not None:
            prerolls = compute_music_prerolls(soundscape, asset_lib)
        timeline = build_chapter_timeline(
            stems,
            scene_gap_ms=int(scene_gap_sec * 1000),
            line_gap_ms=line_gap_ms,
            trim_silence=trim_silence,
            scene_preroll_ms=prerolls or None,
        )
        dialogue_clips = timeline.tracks[0].clips if timeline.tracks else []
        inventory = StemInventory(ws, chapter_id)
        index = assemble_index(
            chapter_id,
            soundscape,
            dialogue_clips,
            inventory=inventory,
            asset_lib=asset_lib,
            include_asset_timing=include_asset_timing,
            include_line_energy_peaks=include_line_energy_peaks,
            prerolls=prerolls,
            generated_with={
                "scene_gap_ms": int(scene_gap_sec * 1000),
                "line_gap_ms": line_gap_ms,
                "trim_silence": trim_silence,
                "sample_rate": timeline.sample_rate,
            },
        )
        if not dialogue_clips:
            index["warnings"].append(
                "no dialogue stems discovered; scene/line boundaries are empty",
            )
    finally:
        asset_lib.close()
    return index
