"""Chapter timeline index — a read-only *derived* read-model. (Spec Section A)

This builds a precise, typed view of a chapter's timeline (dialogue lines,
scene boundaries, soundscape placements, anchors, and forbidden/caution
regions) by **reusing the renderer's own resolution path** so the index can
never drift from what ``mix_chapter`` will actually produce.

Source of truth is the durable state (``stems`` + ``manifest.json`` +
``soundscape.json``). ``timeline_index.json`` (written by the tool layer) is a
derived artifact — never authoritative. Positions here are *derived for
display*; the only durable positional knob remains ``SFXEntry.offset_ms`` in
``soundscape.json``.

Position resolution, per kind, avoids reinventing math (see the module
docstring rationale in ``docs/TIMELINE_SURGEON.md``):

- **SFX** — resolved per-entry via the renderer's ``_resolve_sfx_position``,
  threading ``parent_scene_idx=scene.scene_idx`` exactly as the renderer does.
- **Ambience** — derived directly as ``(scene_start, scene_duration)`` (the
  renderer does the same; zero divergence risk).
- **Music** — read back from ``load_soundscape_tracks`` so the bed-crossfade
  mutation is captured, correlated to cues by replaying the renderer's skip
  predicate (``asset_id`` set AND resolves on disk) in scene/cue order.

Synthetic stable ids are minted as ``kind:scene_idx:index`` where ``scene_idx``
is the 0-indexed ``SoundscapeScene.scene_idx`` and ``index`` is the position in
that scene's resolved list (matching ``resolved_*_cues()`` ordering).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal as scipy_signal

from dramatis.audio.asset_timing import AssetTiming, compute_asset_timing
from dramatis.audio.inventory import StemInventory
from dramatis.audio.soundscape import Soundscape, load_soundscape
from dramatis.audio.timeline import (
    _SCENE_RE,
    AudioClip,
    Timeline,
    Track,
    _compute_scene_boundaries,
    _load_clip_audio,
    _resolve_sfx_position,
    build_chapter_timeline,
    compute_music_prerolls,
    load_soundscape_tracks,
)
from dramatis.audio.voice_analysis import _frame_rms_dbfs, _frame_signal

logger = logging.getLogger(__name__)

# Renderer defaults — kept in lock-step with build_chapter_timeline / the
# mix_chapter tool so the index reflects a default mix. Callers that mixed
# with non-default values pass overrides.
_DEFAULT_SCENE_GAP_MS = 1500
_DEFAULT_LINE_GAP_MS = 0

# Energy-peak detection (reuses voice_analysis framing). Min syllable spacing
# and prominence match the speech-rate detector so the envelope is identical.
_PEAK_MIN_SPACING_SEC = 0.15
_PEAK_PROMINENCE_DB = 3.0

# Region heuristics.
_DENSE_OVERLAP_THRESHOLD = 3


# ---------------------------------------------------------------------------
# Typed read-model
# ---------------------------------------------------------------------------


class TimelineAnchor(BaseModel):
    """A named instant on the timeline that a patch op can target by id."""

    anchor_id: str = Field(
        description="Stable id, e.g. 'energy_peak:0:3', 'scene_start:1'.",
    )
    kind: str = Field(
        description=(
            "chapter_start|chapter_end|scene_start|scene_end|line_start|"
            "line_end|energy_peak|clip_start|clip_peak|soundscape_event"
        ),
    )
    time_ms: int = Field(description="Absolute position on the timeline (ms).")
    scene_idx: int | None = None
    line_index: int | None = None
    clip_id: str | None = None
    label: str = ""


class DialogueLine(BaseModel):
    """A rendered dialogue/narration line. Not patchable — sequential stem."""

    line_id: str = Field(description="Synthetic id 'dialogue:scene:index'.")
    scene_idx: int
    line_index: int
    character: str | None = None
    line_type: str = ""
    text: str = ""
    start_ms: int
    end_ms: int
    path: str = Field(description="Stem path relative to the workspace root.")
    energy_peak_ms: int | None = Field(
        default=None,
        description="Absolute time of the stressed-syllable energy peak (ms).",
    )


class SoundscapeEntry(BaseModel):
    """A resolved soundscape placement (sfx/music/ambience) for display."""

    clip_id: str = Field(description="Synthetic id 'kind:scene:index'.")
    kind: str = Field(description="sfx|music|ambience")
    scene_idx: int
    index: int
    asset_id: str | None = None
    category: str = Field(
        default="",
        description="sfx trigger | music role | 'ambience'.",
    )
    description: str = ""
    start_ms: int | None = Field(
        default=None,
        description="Resolved absolute start (None if unresolvable).",
    )
    duration_ms: int = 0
    gain_db: float = 0.0
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    offset_ms: int | None = Field(
        default=None, description="SFX positional knob (sfx only).",
    )
    trigger: str | None = None
    role: str | None = None
    warnings: list[str] = Field(default_factory=list)


class SceneBoundary(BaseModel):
    """A scene's [start, end] span, reusing the renderer's boundary math."""

    scene_idx: int
    scene_key: str = Field(description="1-indexed stem key, e.g. '001'.")
    start_ms: int
    end_ms: int
    title: str = ""


class TimelineRegion(BaseModel):
    """A forbidden/caution time window for placement review."""

    kind: str = Field(
        description="foreground_dialogue|dense_overlap|music_tail",
    )
    start_ms: int
    end_ms: int
    severity: str = Field(description="forbidden|caution")
    reason: str = ""


class TimelineIndex(BaseModel):
    """The full derived read-model for one chapter's timeline."""

    chapter_id: str
    duration_ms: int = 0
    sample_rate: int = 0
    scene_gap_ms: int = _DEFAULT_SCENE_GAP_MS
    dialogue: list[DialogueLine] = Field(default_factory=list)
    scenes: list[SceneBoundary] = Field(default_factory=list)
    soundscape: list[SoundscapeEntry] = Field(default_factory=list)
    anchors: list[TimelineAnchor] = Field(default_factory=list)
    regions: list[TimelineRegion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mono(audio: np.ndarray) -> np.ndarray:
    """(channels, samples) | (samples,) → (samples,) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return arr.mean(axis=0).astype(np.float32, copy=False)


def _energy_peak_offset_ms(samples: np.ndarray, sr: int) -> int | None:
    """Intra-line stressed-syllable offset (ms), or None if undetectable.

    Reuses the broadband per-frame RMS-dBFS envelope and the ``find_peaks``
    invocation from ``voice_analysis`` (same framing, distance, prominence),
    then converts the chosen frame index → ms (this extraction is new code).
    Picks the highest-envelope peak in the line.
    """
    if sr <= 0:
        return None
    frames, _frame_len, hop_len = _frame_signal(samples, sr)
    if frames.shape[0] < 3:
        return None
    envelope_db = _frame_rms_dbfs(frames)
    hop_sec = hop_len / sr
    min_distance_frames = max(
        1, int(round(_PEAK_MIN_SPACING_SEC / max(hop_sec, 1e-6))),
    )
    peaks, _props = scipy_signal.find_peaks(
        envelope_db,
        distance=min_distance_frames,
        prominence=_PEAK_PROMINENCE_DB,
    )
    if peaks.size == 0:
        return None
    best_frame = int(peaks[int(np.argmax(envelope_db[peaks]))])
    return int(round(best_frame * hop_len / sr * 1000.0))


def _safe_asset_timing(path: Path | None) -> AssetTiming | None:
    """Compute asset timing, swallowing any decode error (warnings, not crash)."""
    if path is None:
        return None
    try:
        audio, sr = _load_clip_audio(path, target_sr=None)
        return compute_asset_timing(audio, sr)
    except Exception as exc:  # noqa: BLE001 — derived index must never crash
        logger.warning("Asset timing failed for %s: %s", path, exc)
        return None


def _rel(ws_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(ws_root))
    except ValueError:
        return str(path)


def resolve_anchor(index: TimelineIndex, anchor_id: str) -> int | None:
    """Return the absolute time (ms) for an anchor id, or None if absent."""
    for anchor in index.anchors:
        if anchor.anchor_id == anchor_id:
            return anchor.time_ms
    return None


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _build_dialogue_lines(
    ws_root: Path,
    dialogue_clips: list[AudioClip],
    entries: list,  # list[StemEntry]; positional zip with dialogue_clips
    *,
    include_energy_peaks: bool,
    warnings: list[str],
) -> list[DialogueLine]:
    """Build dialogue line entries with per-scene line indices + energy peaks.

    ``dialogue_clips`` and ``entries`` are the SAME stems in the SAME order
    (both sorted by stem label), so they zip 1:1.
    """
    lines: list[DialogueLine] = []
    scene_counters: dict[int, int] = {}
    entry_by_stem = {e.audio_path.stem: e for e in entries}

    for clip in dialogue_clips:
        stem = clip.source_path.stem
        m = _SCENE_RE.match(stem)
        if m:
            scene_idx = int(m.group(1)) - 1
        else:
            entry = entry_by_stem.get(stem)
            scene_idx = entry.scene_idx if entry else 0
            warnings.append(f"stem {stem!r} has no parseable scene number")
        line_index = scene_counters.get(scene_idx, 0)
        scene_counters[scene_idx] = line_index + 1

        entry = entry_by_stem.get(stem)
        duration = clip.duration_ms if clip.duration_ms > 0 else 0
        if duration == 0:
            warnings.append(f"dialogue line {stem!r} has duration_ms=0")

        energy_peak_ms: int | None = None
        if include_energy_peaks:
            try:
                audio, sr = _load_clip_audio(clip.source_path, target_sr=None)
                offset = _energy_peak_offset_ms(_mono(audio), sr)
                if offset is not None:
                    energy_peak_ms = clip.start_ms + offset
            except Exception as exc:  # noqa: BLE001 — never crash on one stem
                logger.warning("Energy peak failed for %s: %s", stem, exc)

        lines.append(DialogueLine(
            line_id=f"dialogue:{scene_idx}:{line_index}",
            scene_idx=scene_idx,
            line_index=line_index,
            character=entry.character if entry else None,
            line_type=entry.line_type if entry else "",
            text=entry.text if entry else "",
            start_ms=clip.start_ms,
            end_ms=clip.start_ms + duration,
            path=_rel(ws_root, clip.source_path),
            energy_peak_ms=energy_peak_ms,
        ))
    return lines


def _correlate_music_clips(
    soundscape: Soundscape,
    scene_boundaries: dict[str, tuple[int, int]],
    asset_library,
    music_clips: list[AudioClip],
) -> dict[tuple[int, int], AudioClip]:
    """Map (scene_idx, cue_index) → read-back music AudioClip.

    Replays the renderer's FULL skip predicate in scene/cue order so the Nth
    surviving cue maps to the Nth music clip:

    1. whole-scene skip when the scene has no dialogue boundary
       (``load_soundscape_tracks`` ``continue``s, timeline.py:254-260), then
    2. per-cue skip when ``asset_id`` is unset or does not resolve on disk.

    Omitting (1) would advance the clip cursor for a scene the renderer
    produced no clips for, desyncing every entry from the first bound-less
    scene onward.
    """
    mapping: dict[tuple[int, int], AudioClip] = {}
    clip_i = 0
    for scene in soundscape.scenes:
        scene_key = str(scene.scene_idx + 1).zfill(3)
        if scene_boundaries.get(scene_key) is None:
            continue
        for idx, cue in enumerate(scene.resolved_music_cues()):
            if cue.asset_id and asset_library.resolve_path(cue.asset_id):
                if clip_i < len(music_clips):
                    mapping[(scene.scene_idx, idx)] = music_clips[clip_i]
                    clip_i += 1
    return mapping


def _build_soundscape_entries(
    soundscape: Soundscape,
    dialogue_clips: list[AudioClip],
    scene_boundaries: dict[str, tuple[int, int]],
    inventory: StemInventory,
    asset_library,
    sc_tracks: list[Track],
    *,
    include_asset_timing: bool,
    warnings: list[str],
) -> list[SoundscapeEntry]:
    music_clips = next(
        (t.clips for t in sc_tracks if t.name == "music"), [],
    )
    music_map = _correlate_music_clips(
        soundscape, scene_boundaries, asset_library, music_clips,
    )

    out: list[SoundscapeEntry] = []
    for scene in soundscape.scenes:
        scene_key = str(scene.scene_idx + 1).zfill(3)
        bounds = scene_boundaries.get(scene_key)
        if bounds is None:
            warnings.append(
                f"scene {scene.scene_idx} has no dialogue clips; "
                "its soundscape entries are listed but unplaced",
            )
        scene_start, scene_end = bounds if bounds else (None, None)
        scene_dur = (
            scene_end - scene_start
            if scene_start is not None and scene_end is not None
            else 0
        )

        # Ambience — derived directly (scene_start, scene_duration).
        for idx, layer in enumerate(scene.resolved_ambience_layers()):
            entry_warnings: list[str] = []
            path = (
                asset_library.resolve_path(layer.asset_id)
                if layer.asset_id else None
            )
            if not layer.asset_id:
                entry_warnings.append("ambience layer has no asset_id")
            elif path is None:
                entry_warnings.append(
                    f"ambience asset {layer.asset_id!r} not found on disk",
                )
            out.append(SoundscapeEntry(
                clip_id=f"ambience:{scene.scene_idx}:{idx}",
                kind="ambience",
                scene_idx=scene.scene_idx,
                index=idx,
                asset_id=layer.asset_id,
                category="ambience",
                description=layer.description,
                start_ms=scene_start,
                duration_ms=scene_dur,
                gain_db=layer.gain_db,
                fade_in_ms=layer.fade_in_ms,
                fade_out_ms=layer.fade_out_ms,
                warnings=entry_warnings,
            ))

        # Music — read back from the renderer (captures bed crossfade).
        for idx, cue in enumerate(scene.resolved_music_cues()):
            entry_warnings = []
            clip = music_map.get((scene.scene_idx, idx))
            if not cue.asset_id:
                entry_warnings.append("music cue has no asset_id")
            elif clip is None:
                if asset_library.resolve_path(cue.asset_id) is None:
                    entry_warnings.append(
                        f"music asset {cue.asset_id!r} not found on disk; "
                        "not placed",
                    )
                else:
                    entry_warnings.append(
                        "music cue not placed (scene has no dialogue boundary)",
                    )
            start_ms = clip.start_ms if clip is not None else None
            duration_ms = clip.duration_ms if clip is not None else cue.duration_ms
            # A one-shot cue with duration_ms==0 means "play the whole file";
            # the renderer occupies the full asset length (and its fade tail).
            # Resolve it so region math (music_tail / dense_overlap) sees it.
            if clip is not None and duration_ms == 0 and include_asset_timing:
                timing = _safe_asset_timing(
                    asset_library.resolve_path(cue.asset_id) if cue.asset_id else None,
                )
                if timing is not None:
                    duration_ms = timing.duration_ms
            out.append(SoundscapeEntry(
                clip_id=f"music:{scene.scene_idx}:{idx}",
                kind="music",
                scene_idx=scene.scene_idx,
                index=idx,
                asset_id=cue.asset_id,
                category=cue.role,
                role=cue.role,
                description=cue.description,
                start_ms=start_ms,
                duration_ms=duration_ms,
                gain_db=cue.gain_db,
                fade_in_ms=cue.fade_in_ms,
                fade_out_ms=cue.fade_out_ms,
                warnings=entry_warnings,
            ))

        # SFX — resolve position via the renderer's own per-entry function.
        for idx, sfx in enumerate(scene.sfx):
            entry_warnings = []
            position = _resolve_sfx_position(
                sfx, dialogue_clips, inventory, scene_boundaries,
                parent_scene_idx=scene.scene_idx,
            )
            if position is None:
                entry_warnings.append(
                    f"SFX trigger {sfx.trigger!r} did not resolve to a "
                    "timeline position",
                )
            path = (
                asset_library.resolve_path(sfx.asset_id)
                if sfx.asset_id else None
            )
            duration_ms = 0
            if not sfx.asset_id:
                entry_warnings.append("SFX has no asset_id")
            elif path is None:
                entry_warnings.append(
                    f"SFX asset {sfx.asset_id!r} not found on disk",
                )
            elif include_asset_timing:
                timing = _safe_asset_timing(path)
                if timing is not None:
                    duration_ms = timing.duration_ms

            out.append(SoundscapeEntry(
                clip_id=f"sfx:{scene.scene_idx}:{idx}",
                kind="sfx",
                scene_idx=scene.scene_idx,
                index=idx,
                asset_id=sfx.asset_id,
                category=sfx.trigger,
                trigger=sfx.trigger,
                description=sfx.description,
                start_ms=position,
                duration_ms=duration_ms,
                gain_db=sfx.gain_db,
                fade_out_ms=sfx.fade_out_ms,
                offset_ms=sfx.offset_ms,
                warnings=entry_warnings,
            ))
    return out


def _build_anchors(
    duration_ms: int,
    scenes: list[SceneBoundary],
    dialogue: list[DialogueLine],
    soundscape: list[SoundscapeEntry],
    sfx_timings: dict[str, AssetTiming],
) -> list[TimelineAnchor]:
    anchors: list[TimelineAnchor] = [
        TimelineAnchor(anchor_id="chapter_start", kind="chapter_start", time_ms=0),
        TimelineAnchor(
            anchor_id="chapter_end", kind="chapter_end", time_ms=duration_ms,
        ),
    ]
    for sb in scenes:
        anchors.append(TimelineAnchor(
            anchor_id=f"scene_start:{sb.scene_idx}", kind="scene_start",
            time_ms=sb.start_ms, scene_idx=sb.scene_idx,
        ))
        anchors.append(TimelineAnchor(
            anchor_id=f"scene_end:{sb.scene_idx}", kind="scene_end",
            time_ms=sb.end_ms, scene_idx=sb.scene_idx,
        ))
    for line in dialogue:
        anchors.append(TimelineAnchor(
            anchor_id=f"line_start:{line.scene_idx}:{line.line_index}",
            kind="line_start", time_ms=line.start_ms,
            scene_idx=line.scene_idx, line_index=line.line_index,
        ))
        anchors.append(TimelineAnchor(
            anchor_id=f"line_end:{line.scene_idx}:{line.line_index}",
            kind="line_end", time_ms=line.end_ms,
            scene_idx=line.scene_idx, line_index=line.line_index,
        ))
        if line.energy_peak_ms is not None:
            anchors.append(TimelineAnchor(
                anchor_id=f"energy_peak:{line.scene_idx}:{line.line_index}",
                kind="energy_peak", time_ms=line.energy_peak_ms,
                scene_idx=line.scene_idx, line_index=line.line_index,
            ))
    for entry in soundscape:
        if entry.start_ms is None:
            continue
        anchors.append(TimelineAnchor(
            anchor_id=f"clip_start:{entry.clip_id}", kind="clip_start",
            time_ms=entry.start_ms, clip_id=entry.clip_id,
        ))
        anchors.append(TimelineAnchor(
            anchor_id=f"soundscape_event:{entry.clip_id}",
            kind="soundscape_event", time_ms=entry.start_ms,
            clip_id=entry.clip_id,
        ))
        timing = sfx_timings.get(entry.clip_id)
        if timing is not None:
            anchors.append(TimelineAnchor(
                anchor_id=f"clip_peak:{entry.clip_id}", kind="clip_peak",
                time_ms=entry.start_ms + timing.peak_ms, clip_id=entry.clip_id,
            ))
    return anchors


def _build_regions(
    dialogue: list[DialogueLine],
    soundscape: list[SoundscapeEntry],
) -> list[TimelineRegion]:
    regions: list[TimelineRegion] = []

    # Foreground dialogue spans — loud SFX over these masks the voice.
    for line in dialogue:
        if line.end_ms > line.start_ms:
            regions.append(TimelineRegion(
                kind="foreground_dialogue",
                start_ms=line.start_ms, end_ms=line.end_ms,
                severity="caution",
                reason=f"dialogue line {line.line_id} is in the foreground",
            ))

    # Music/riser tails — the fade-out region can bleed across a line start.
    for entry in soundscape:
        if (
            entry.kind == "music"
            and entry.start_ms is not None
            and entry.duration_ms > 0
            and entry.fade_out_ms > 0
        ):
            tail_start = entry.start_ms + entry.duration_ms - entry.fade_out_ms
            regions.append(TimelineRegion(
                kind="music_tail",
                start_ms=max(entry.start_ms, tail_start),
                end_ms=entry.start_ms + entry.duration_ms,
                severity="caution",
                reason=f"{entry.role or 'music'} tail for {entry.clip_id}",
            ))

    # Dense-overlap windows — many concurrent soundscape clips.
    events: list[tuple[int, int]] = []
    for entry in soundscape:
        if entry.start_ms is None or entry.duration_ms <= 0:
            continue
        events.append((entry.start_ms, 1))
        events.append((entry.start_ms + entry.duration_ms, -1))
    events.sort()
    depth = 0
    window_start: int | None = None
    for time_ms, delta in events:
        prev_depth = depth
        depth += delta
        if prev_depth < _DENSE_OVERLAP_THRESHOLD <= depth:
            window_start = time_ms
        elif prev_depth >= _DENSE_OVERLAP_THRESHOLD > depth and window_start is not None:
            regions.append(TimelineRegion(
                kind="dense_overlap",
                start_ms=window_start, end_ms=time_ms, severity="caution",
                reason=f"{_DENSE_OVERLAP_THRESHOLD}+ overlapping soundscape clips",
            ))
            window_start = None
    return regions


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def build_timeline_index(
    ws,  # ProductionWorkspace — duck-typed to avoid an import cycle
    chapter_id: str,
    *,
    include_asset_timing: bool = True,
    include_energy_peaks: bool = True,
    scene_gap_ms: int = _DEFAULT_SCENE_GAP_MS,
    line_gap_ms: int = _DEFAULT_LINE_GAP_MS,
    trim_silence: bool = False,
) -> TimelineIndex:
    """Build the derived read-model for ``chapter_id``.

    Never raises on missing/odd data — it accumulates ``warnings`` instead.
    ``ws`` must expose ``.root`` (a ``ProductionWorkspace``).

    ``include_asset_timing`` resolves per-asset timing (SFX/music durations,
    clip_peak anchors) by decoding asset files. ``include_energy_peaks``
    (a SEPARATE knob, on by default) detects the per-line stressed-syllable
    anchor by decoding dialogue stems — it is a core anchor the align tool
    targets, so it is intentionally NOT gated by ``include_asset_timing``.
    """
    from dramatis.assets.library import AssetLibrary

    ws_root: Path = ws.root
    warnings: list[str] = []

    inventory = StemInventory(ws, chapter_id)
    entries = inventory.list_stems()
    stems = [e.audio_path for e in entries]

    if not stems:
        warnings.append(f"no stems found for chapter {chapter_id!r}")
        return TimelineIndex(
            chapter_id=chapter_id, scene_gap_ms=scene_gap_ms, warnings=warnings,
        )

    soundscape = load_soundscape(ws_root, chapter_id)
    if soundscape is None:
        warnings.append("no soundscape.json — index has dialogue/anchors only")

    asset_library = AssetLibrary(ws_root)
    try:
        prerolls: dict[int, int] = {}
        if soundscape is not None:
            prerolls = compute_music_prerolls(soundscape, asset_library)

        timeline = build_chapter_timeline(
            stems,
            scene_gap_ms=scene_gap_ms,
            line_gap_ms=line_gap_ms,
            trim_silence=trim_silence,
            scene_preroll_ms=prerolls or None,
        )
        dialogue_clips = timeline.tracks[0].clips if timeline.tracks else []
        scene_boundaries = _compute_scene_boundaries(dialogue_clips)

        sc_tracks: list[Track] = []
        if soundscape is not None:
            sc_tracks = load_soundscape_tracks(
                soundscape, dialogue_clips, inventory, asset_library,
                scene_preroll_ms=prerolls or None,
            )

        # Total duration across dialogue + soundscape tracks.
        full_timeline = Timeline(
            tracks=[*timeline.tracks, *sc_tracks],
            sample_rate=timeline.sample_rate,
        )
        duration_ms = full_timeline.total_duration_ms()

        dialogue = _build_dialogue_lines(
            ws_root, dialogue_clips, entries,
            include_energy_peaks=include_energy_peaks, warnings=warnings,
        )

        scenes = [
            SceneBoundary(
                scene_idx=int(key) - 1,
                scene_key=key,
                start_ms=start,
                end_ms=end,
                title=_scene_title(soundscape, int(key) - 1),
            )
            for key, (start, end) in sorted(scene_boundaries.items())
        ]

        soundscape_entries: list[SoundscapeEntry] = []
        if soundscape is not None:
            soundscape_entries = _build_soundscape_entries(
                soundscape, dialogue_clips, scene_boundaries, inventory,
                asset_library, sc_tracks,
                include_asset_timing=include_asset_timing, warnings=warnings,
            )

        # SFX asset-timing for clip_peak anchors (band-aware peak comes later
        # in the align tool; here the broadband peak suffices for display).
        sfx_timings: dict[str, AssetTiming] = {}
        if include_asset_timing:
            for entry in soundscape_entries:
                if entry.kind != "sfx" or entry.start_ms is None or not entry.asset_id:
                    continue
                path = asset_library.resolve_path(entry.asset_id)
                timing = _safe_asset_timing(path)
                if timing is not None:
                    sfx_timings[entry.clip_id] = timing

        anchors = _build_anchors(
            duration_ms, scenes, dialogue, soundscape_entries, sfx_timings,
        )
        regions = _build_regions(dialogue, soundscape_entries)

        return TimelineIndex(
            chapter_id=chapter_id,
            duration_ms=duration_ms,
            sample_rate=timeline.sample_rate,
            scene_gap_ms=scene_gap_ms,
            dialogue=dialogue,
            scenes=scenes,
            soundscape=soundscape_entries,
            anchors=anchors,
            regions=regions,
            warnings=warnings,
        )
    finally:
        asset_library.close()


def _scene_title(soundscape: Soundscape | None, scene_idx: int) -> str:
    if soundscape is None:
        return ""
    for scene in soundscape.scenes:
        if scene.scene_idx == scene_idx:
            return scene.title
    return ""


__all__ = [
    "DialogueLine",
    "SceneBoundary",
    "SoundscapeEntry",
    "TimelineAnchor",
    "TimelineIndex",
    "TimelineRegion",
    "build_timeline_index",
    "resolve_anchor",
]
