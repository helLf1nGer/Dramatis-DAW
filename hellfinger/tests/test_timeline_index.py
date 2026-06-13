"""Tests for the derived timeline read-model (dramatis.audio.timeline_index).

Builds a real on-disk fake chapter (stems + manifest + registered assets +
soundscape) so StemInventory + build_chapter_timeline + load_soundscape_tracks
all run for real, and the index is asserted to match the renderer rather than a
re-derived guess. Stems are written at a NON-default 32 kHz so "sample_rate is
read from the stem" is actually tested (not the renderer's 44.1 kHz default).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydub.generators import Sine

from dramatis.assets.library import AssetLibrary, AssetMetadata, generate_asset_id
from dramatis.audio.inventory import (
    Manifest,
    ManifestItem,
    StemInventory,
    write_manifest,
)
from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
    save_soundscape,
)
from dramatis.audio.timeline import (
    _write_wav,
    build_chapter_timeline,
    compute_music_prerolls,
    load_soundscape_tracks,
)
from dramatis.audio.timeline_index import (
    DialogueLine,
    SoundscapeEntry,
    TimelineIndex,
    build_timeline_index,
    resolve_anchor,
)
from dramatis.workspace.manager import ProductionWorkspace

_SR = 32_000  # non-default on purpose


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _write_tone_stem(path: Path, duration_ms: int, freq: int = 440) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Sine(freq, sample_rate=_SR).to_audio_segment(duration=duration_ms).export(
        str(path), format="wav",
    )


def _write_syllabic_stem(path: Path, duration_ms: int = 900) -> None:
    """A line with three energy bumps so find_peaks locates a stressed peak."""
    n = int(_SR * duration_ms / 1000)
    t = np.arange(n) / _SR
    sig = np.zeros(n, dtype=np.float32)
    for center in (0.2, 0.5, 0.75):
        env = np.exp(-0.5 * ((t - center) / 0.04) ** 2)
        sig += (0.5 * env * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    _write_wav(path, sig, _SR)


def _add_asset(lib: AssetLibrary, ws_root: Path, *, category: str, name: str,
               duration_ms: int = 500) -> str:
    asset_id = generate_asset_id()
    audio_path = ws_root / "tmp_audio" / f"{asset_id}.wav"
    _write_tone_stem(audio_path, duration_ms, freq=660)
    meta = AssetMetadata(
        id=asset_id, category=category, name=name,
        source="user", license="CC0", file_path="",
    )
    lib.add(meta, audio_path=audio_path)
    return asset_id


def _make_chapter(ws: ProductionWorkspace) -> dict:
    """Write stems + manifest + assets + soundscape; return asset ids."""
    stems_dir = ws.root / "stems" / "ch01"
    _write_syllabic_stem(stems_dir / "s001_l001_narration.wav", 900)
    _write_tone_stem(stems_dir / "s001_l002_dialogue.wav", 800)
    _write_tone_stem(stems_dir / "s002_l001_dialogue.wav", 1200)

    write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
        ManifestItem(
            stem_label="s001_l001_narration", line_type="NARRATION",
            scene_idx=0, start_line_idx=0, end_line_idx=1,
            provider="t", voice_id="v1", text="A bell tolled.", fingerprint="f1",
        ),
        ManifestItem(
            stem_label="s001_l002_dialogue", line_type="DIALOGUE",
            character="Alice", scene_idx=0, start_line_idx=1, end_line_idx=2,
            provider="t", voice_id="v2", text="Hello there.", fingerprint="f2",
        ),
        ManifestItem(
            stem_label="s002_l001_dialogue", line_type="DIALOGUE",
            character="Bob", scene_idx=1, start_line_idx=0, end_line_idx=1,
            provider="t", voice_id="v3", text="Goodbye.", fingerprint="f3",
        ),
    ]))

    lib = AssetLibrary(ws.root)
    try:
        amb = _add_asset(lib, ws.root, category="AMBIENCE", name="rain")
        mus = _add_asset(lib, ws.root, category="MUSIC", name="piano")
        sfx0 = _add_asset(lib, ws.root, category="SFX", name="bell")
        sfx1 = _add_asset(lib, ws.root, category="SFX", name="door")
    finally:
        lib.close()

    soundscape = Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0,
            title="Opening",
            ambience=AmbienceLayer(asset_id=amb, description="rain", gain_db=-18.0),
            music=MusicLayer(asset_id=mus, description="piano bed", role="bed"),
            sfx=[SFXEntry(
                asset_id=sfx0, description="bell toll",
                trigger="at_scene_start", gain_db=-8.0,
            )],
        ),
        SoundscapeScene(
            scene_idx=1,
            title="Departure",
            # No anchor → must resolve against parent scene 1 (key "002").
            sfx=[SFXEntry(
                asset_id=sfx1, description="door slam",
                trigger="at_scene_start", gain_db=-8.0,
            )],
        ),
    ])
    save_soundscape(ws.root, soundscape)
    return {"amb": amb, "mus": mus, "sfx0": sfx0, "sfx1": sfx1}


@pytest.fixture
def workspace(tmp_path: Path) -> ProductionWorkspace:
    return ProductionWorkspace.create(tmp_path, "test-novel")


@pytest.fixture
def chapter(workspace: ProductionWorkspace) -> ProductionWorkspace:
    _make_chapter(workspace)
    return workspace


def _entry(index: TimelineIndex, clip_id: str) -> SoundscapeEntry:
    for e in index.soundscape:
        if e.clip_id == clip_id:
            return e
    raise AssertionError(f"no soundscape entry {clip_id!r}")


def _line(index: TimelineIndex, line_id: str) -> DialogueLine:
    for line in index.dialogue:
        if line.line_id == line_id:
            return line
    raise AssertionError(f"no dialogue line {line_id!r}")


def _scene_start(index: TimelineIndex, scene_idx: int) -> int:
    for sb in index.scenes:
        if sb.scene_idx == scene_idx:
            return sb.start_ms
    raise AssertionError(f"no scene {scene_idx}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBuildTimelineIndex:
    def test_synthetic_ids_and_dialogue(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")

        line_ids = {line.line_id for line in index.dialogue}
        assert line_ids == {"dialogue:0:0", "dialogue:0:1", "dialogue:1:0"}
        clip_ids = {e.clip_id for e in index.soundscape}
        assert {"sfx:0:0", "sfx:1:0", "music:0:0", "ambience:0:0"} <= clip_ids

        # Dialogue metadata threaded from the manifest.
        alice = _line(index, "dialogue:0:1")
        assert alice.character == "Alice"
        assert alice.line_type == "DIALOGUE"
        assert alice.text == "Hello there."
        # Sequential placement: line 0 ends where line 1 starts.
        narr = _line(index, "dialogue:0:0")
        assert narr.start_ms == 0
        assert alice.start_ms == narr.end_ms

    def test_sample_rate_read_from_stem(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        # 32 kHz, NOT the renderer's 44.1 kHz default nor a hardcoded 24 kHz.
        assert index.sample_rate == _SR

    def test_sfx_scene0_resolves_to_scene_start(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        sfx0 = _entry(index, "sfx:0:0")
        assert sfx0.kind == "sfx"
        assert sfx0.trigger == "at_scene_start"
        assert sfx0.offset_ms == 0
        assert sfx0.start_ms == _scene_start(index, 0) == 0

    def test_parent_scene_idx_places_scene1_sfx_at_scene1(
        self, chapter: ProductionWorkspace,
    ):
        """A scene-1 SFX with no anchor must land on scene 1's boundary, not 0.

        This is the verified bug class: a default parent_scene_idx=0 would
        mis-place every SFX in scenes N>0.
        """
        index = build_timeline_index(chapter, "ch01")
        sfx1 = _entry(index, "sfx:1:0")
        scene1_start = _scene_start(index, 1)
        assert scene1_start > 1000  # scene 2 is well past the origin
        assert sfx1.start_ms == scene1_start
        # And explicitly NOT placed at the scene-0 boundary.
        assert sfx1.start_ms != _scene_start(index, 0)

    def test_music_position_matches_renderer(self, chapter: ProductionWorkspace):
        """Music start/duration are read back from load_soundscape_tracks."""
        index = build_timeline_index(chapter, "ch01")
        music = _entry(index, "music:0:0")

        # Re-run the renderer path independently and compare.
        from dramatis.audio.soundscape import load_soundscape
        soundscape = load_soundscape(chapter.root, "ch01")
        inventory = StemInventory(chapter, "ch01")
        stems = [e.audio_path for e in inventory.list_stems()]
        lib = AssetLibrary(chapter.root)
        try:
            prerolls = compute_music_prerolls(soundscape, lib)
            timeline = build_chapter_timeline(stems, scene_preroll_ms=prerolls or None)
            tracks = load_soundscape_tracks(
                soundscape, timeline.tracks[0].clips, inventory, lib,
                scene_preroll_ms=prerolls or None,
            )
        finally:
            lib.close()
        music_clip = next(t.clips[0] for t in tracks if t.name == "music")

        assert music.start_ms == music_clip.start_ms
        assert music.duration_ms == music_clip.duration_ms
        assert music.role == "bed"

    def test_ambience_derived_to_scene_span(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        amb = _entry(index, "ambience:0:0")
        sb = next(s for s in index.scenes if s.scene_idx == 0)
        assert amb.start_ms == sb.start_ms
        assert amb.duration_ms == sb.end_ms - sb.start_ms

    def test_energy_peak_anchor_within_line(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        # The narration stem is syllabic → an energy peak should be detected
        # inside the line span.
        narr = _line(index, "dialogue:0:0")
        assert narr.energy_peak_ms is not None
        assert narr.start_ms < narr.energy_peak_ms < narr.end_ms
        assert resolve_anchor(index, "energy_peak:0:0") == narr.energy_peak_ms

    def test_anchors_present_and_resolvable(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        assert resolve_anchor(index, "chapter_start") == 0
        assert resolve_anchor(index, "chapter_end") == index.duration_ms
        assert resolve_anchor(index, "scene_start:1") == _scene_start(index, 1)
        assert resolve_anchor(index, "garbage:99:99") is None
        # The sfx clip's start is exposed as a soundscape_event anchor.
        sfx0 = _entry(index, "sfx:0:0")
        assert resolve_anchor(index, "soundscape_event:sfx:0:0") == sfx0.start_ms

    def test_foreground_dialogue_regions(self, chapter: ProductionWorkspace):
        index = build_timeline_index(chapter, "ch01")
        fg = [r for r in index.regions if r.kind == "foreground_dialogue"]
        # One region per non-empty dialogue line.
        assert len(fg) == len(index.dialogue)
        assert all(r.severity == "caution" for r in fg)

    def test_clip_peak_anchor_offset_by_asset_peak(
        self, chapter: ProductionWorkspace,
    ):
        index = build_timeline_index(chapter, "ch01")
        sfx0 = _entry(index, "sfx:0:0")
        clip_peak = resolve_anchor(index, "clip_peak:sfx:0:0")
        # clip_peak = clip start + the asset's own peak offset (>= start).
        assert clip_peak is not None
        assert clip_peak >= sfx0.start_ms

    def test_include_asset_timing_false_keeps_energy_peaks(
        self, chapter: ProductionWorkspace,
    ):
        # Energy peaks are decoupled from asset timing: disabling asset timing
        # must NOT drop the line-level energy_peak anchors the align tool
        # targets. It only drops SFX asset-derived duration + clip_peak.
        index = build_timeline_index(chapter, "ch01", include_asset_timing=False)
        assert _line(index, "dialogue:0:0").energy_peak_ms is not None
        assert any(a.kind == "energy_peak" for a in index.anchors)
        assert _entry(index, "sfx:0:0").duration_ms == 0
        assert resolve_anchor(index, "clip_peak:sfx:0:0") is None

    def test_include_energy_peaks_false_drops_energy_anchors(
        self, chapter: ProductionWorkspace,
    ):
        index = build_timeline_index(chapter, "ch01", include_energy_peaks=False)
        assert all(line.energy_peak_ms is None for line in index.dialogue)
        assert not any(a.kind == "energy_peak" for a in index.anchors)


class TestDegradedInputs:
    def test_no_stems_returns_minimal_index(self, workspace: ProductionWorkspace):
        index = build_timeline_index(workspace, "ch01")
        assert index.dialogue == []
        assert index.soundscape == []
        assert any("no stems" in w for w in index.warnings)

    def test_no_soundscape_dialogue_only(self, workspace: ProductionWorkspace):
        stems_dir = workspace.root / "stems" / "ch01"
        _write_tone_stem(stems_dir / "s001_l001_dialogue.wav", 500)
        write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
            ManifestItem(
                stem_label="s001_l001_dialogue", line_type="DIALOGUE",
                character="Solo", scene_idx=0, start_line_idx=0, end_line_idx=1,
                provider="t", voice_id="v1", text="Alone.", fingerprint="f1",
            ),
        ]))
        index = build_timeline_index(workspace, "ch01")
        assert len(index.dialogue) == 1
        assert index.soundscape == []
        assert any("no soundscape" in w for w in index.warnings)

    def test_unresolved_sfx_asset_is_listed_with_warning(
        self, workspace: ProductionWorkspace,
    ):
        """Unlike the renderer (which skips), the index lists an asset-less
        SFX with its resolved position and a warning."""
        stems_dir = workspace.root / "stems" / "ch01"
        _write_tone_stem(stems_dir / "s001_l001_dialogue.wav", 500)
        write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
            ManifestItem(
                stem_label="s001_l001_dialogue", line_type="DIALOGUE",
                scene_idx=0, start_line_idx=0, end_line_idx=1,
                provider="t", voice_id="v1", text="x", fingerprint="f1",
            ),
        ]))
        save_soundscape(workspace.root, Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, sfx=[SFXEntry(
                asset_id="does-not-exist", description="ghost",
                trigger="at_scene_start",
            )]),
        ]))
        index = build_timeline_index(workspace, "ch01")
        sfx = _entry(index, "sfx:0:0")
        assert sfx.start_ms == 0  # position still resolved
        assert any("not found on disk" in w for w in sfx.warnings)

    def test_music_correlation_survives_boundless_scene(
        self, workspace: ProductionWorkspace,
    ):
        """A scene with no dialogue boundary but a resolvable bed must not
        desync the music read-back. The renderer skips the whole scene, so the
        correlator must too — else scene 1's clip would be mis-mapped to scene
        0 and scene 1's real entry dropped to None.
        """
        stems_dir = workspace.root / "stems" / "ch01"
        # Only scene 2 (idx 1) has a dialogue stem → scene 0 has no boundary.
        _write_tone_stem(stems_dir / "s002_l001_dialogue.wav", 800)
        write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
            ManifestItem(
                stem_label="s002_l001_dialogue", line_type="DIALOGUE",
                scene_idx=1, start_line_idx=0, end_line_idx=1,
                provider="t", voice_id="v", text="x", fingerprint="f",
            ),
        ]))
        lib = AssetLibrary(workspace.root)
        try:
            bed0 = _add_asset(lib, workspace.root, category="MUSIC", name="bed0")
            bed1 = _add_asset(lib, workspace.root, category="MUSIC", name="bed1")
        finally:
            lib.close()
        save_soundscape(workspace.root, Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, music=MusicLayer(
                asset_id=bed0, description="bed0", role="bed")),
            SoundscapeScene(scene_idx=1, music=MusicLayer(
                asset_id=bed1, description="bed1", role="bed")),
        ]))
        index = build_timeline_index(workspace, "ch01")

        # Scene 0 (no boundary) is unplaced — matching the renderer skip.
        m0 = _entry(index, "music:0:0")
        assert m0.start_ms is None
        assert any("no dialogue boundary" in w for w in m0.warnings)
        # Scene 1's bed maps to the REAL clip (not desynced to None).
        m1 = _entry(index, "music:1:0")
        assert m1.start_ms is not None
        assert m1.start_ms == _scene_start(index, 1)

    def test_natural_length_music_resolved_for_regions(
        self, workspace: ProductionWorkspace,
    ):
        """A one-shot cue with duration_ms=0 (natural length) is resolved to
        the asset's real length so region heuristics can see its tail."""
        stems_dir = workspace.root / "stems" / "ch01"
        _write_tone_stem(stems_dir / "s001_l001_dialogue.wav", 1000)
        write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
            ManifestItem(
                stem_label="s001_l001_dialogue", line_type="DIALOGUE",
                scene_idx=0, start_line_idx=0, end_line_idx=1,
                provider="t", voice_id="v", text="x", fingerprint="f",
            ),
        ]))
        lib = AssetLibrary(workspace.root)
        try:
            sting = _add_asset(
                lib, workspace.root, category="MUSIC", name="sting",
                duration_ms=600,
            )
        finally:
            lib.close()
        save_soundscape(workspace.root, Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, music_cues=[MusicLayer(
                asset_id=sting, description="closing sting", role="sting")]),
        ]))
        index = build_timeline_index(workspace, "ch01")
        m = _entry(index, "music:0:0")
        assert m.duration_ms > 0  # natural length resolved (~600 ms)
        assert any(r.kind == "music_tail" for r in index.regions)
