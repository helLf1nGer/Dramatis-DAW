"""Tests for dramatis.audio.timeline_index — the derived read-model.

The index is derived/read-only: it mints synthetic IDs that resolve back
to canonical soundscape scene/list addresses, derives SFX absolute timing
via the SAME renderer formula (boundary + offset_ms), and exposes anchors
(scene/line/line_energy_peak/sfx) for alignment. It NEVER writes absolute
start_ms to canonical state.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXAnchor,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
)
from dramatis.audio.timeline import AudioClip, _compute_scene_boundaries, _write_wav
from dramatis.audio.timeline_index import (
    assemble_index,
    compute_aligned_offset,
    compute_line_energy_peak,
    compute_sfx_boundary_abs_ms,
    parse_item_id,
)

_SR = 44100


def _make_dialogue_clips() -> list[AudioClip]:
    return [
        AudioClip(source_path=Path("s001_l001_narration.wav"), start_ms=0, duration_ms=1000),
        AudioClip(source_path=Path("s001_l002_dialogue.wav"), start_ms=1000, duration_ms=800),
        AudioClip(source_path=Path("s002_l001_dialogue.wav"), start_ms=3300, duration_ms=1200),
    ]


def _by_id(items: list[dict], key: str = "item_id") -> dict[str, dict]:
    return {it[key]: it for it in items}


# ---------------------------------------------------------------------------
# Pure formula helpers
# ---------------------------------------------------------------------------


class TestAlignedOffsetFormula:
    def test_basic_offset(self):
        # The headline math: boundary 10000, target 12500, asset peak 600.
        assert compute_aligned_offset(
            target_anchor_abs_ms=12500,
            boundary_abs_ms=10000,
            chosen_asset_peak_ms=600,
        ) == 1900

    def test_requested_offset_shifts_peak(self):
        new = compute_aligned_offset(
            target_anchor_abs_ms=12500,
            boundary_abs_ms=10000,
            chosen_asset_peak_ms=600,
            requested_offset_ms=-50,
        )
        assert new == 1850
        # The peak should land exactly 50 ms before the target anchor.
        derived_start = 10000 + new
        derived_peak = derived_start + 600
        assert derived_peak == 12500 - 50


class TestBoundaryReusesRenderer:
    def test_at_scene_start_boundary_excludes_offset(self):
        clips = _make_dialogue_clips()
        bounds = _compute_scene_boundaries(clips)
        sfx = SFXEntry(description="door", trigger="at_scene_start", offset_ms=200)
        boundary = compute_sfx_boundary_abs_ms(
            sfx, clips, None, bounds, parent_scene_idx=0,
        )
        assert boundary == 0  # scene 0 starts at 0; offset is NOT included

    def test_before_line_boundary_is_line_start(self):
        clips = _make_dialogue_clips()
        bounds = _compute_scene_boundaries(clips)
        sfx = SFXEntry(
            description="laugh",
            trigger="before_line",
            resolved_stem="s001_l002_dialogue",
            anchor=SFXAnchor(scene_idx=0, line_idx=1, line_type="DIALOGUE"),
            offset_ms=-50,
        )
        boundary = compute_sfx_boundary_abs_ms(
            sfx, clips, None, bounds, parent_scene_idx=0,
        )
        assert boundary == 1000  # s001_l002 starts at 1000

    def test_unresolvable_returns_none(self):
        clips = _make_dialogue_clips()
        bounds = _compute_scene_boundaries(clips)
        sfx = SFXEntry(
            description="x",
            trigger="before_line",
            resolved_stem="does_not_exist",
            anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="DIALOGUE"),
        )
        assert compute_sfx_boundary_abs_ms(
            sfx, clips, None, bounds, parent_scene_idx=0,
        ) is None


class TestParseItemId:
    def test_positional_kinds(self):
        assert parse_item_id("sfx:2:0") == ("sfx", 2, 0)
        assert parse_item_id("music:1:3") == ("music", 1, 3)
        assert parse_item_id("ambience:0:1") == ("ambience", 0, 1)

    def test_dialogue(self):
        assert parse_item_id("dialogue:s001_l002_dialogue") == (
            "dialogue", "s001_l002_dialogue", None,
        )

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_item_id("bogus")
        with pytest.raises(ValueError):
            parse_item_id("sfx:2")  # missing index
        with pytest.raises(ValueError):
            parse_item_id("sfx:x:0")  # non-numeric


# ---------------------------------------------------------------------------
# Index assembly (synthetic IDs + resolver payloads + anchors)
# ---------------------------------------------------------------------------


class TestAssembleIndex:
    @pytest.fixture
    def index(self) -> dict:
        clips = _make_dialogue_clips()
        soundscape = Soundscape(
            chapter_id="ch01",
            scenes=[
                SoundscapeScene(
                    scene_idx=0,
                    sfx=[SFXEntry(
                        asset_id="a-laugh",
                        description="giant laugh",
                        trigger="before_line",
                        anchor=SFXAnchor(scene_idx=0, line_idx=1, line_type="DIALOGUE"),
                        resolved_stem="s001_l002_dialogue",
                        offset_ms=-100,
                        gain_db=-9.0,
                        fade_out_ms=400,
                    )],
                    music_cues=[MusicLayer(
                        asset_id="a-music", description="bed", role="bed", gain_db=-22.0,
                    )],
                    ambience_layers=[AmbienceLayer(
                        asset_id="a-amb", description="room tone", gain_db=-18.0,
                    )],
                ),
                SoundscapeScene(
                    scene_idx=1,
                    sfx=[SFXEntry(
                        description="door slam",
                        trigger="at_scene_start",
                        offset_ms=200,
                        gain_db=-6.0,
                    )],
                ),
            ],
        )
        return assemble_index(
            "ch01", soundscape, clips,
            include_asset_timing=False, include_line_energy_peaks=False,
        )

    def test_mints_sfx_id_with_resolver_payload(self, index: dict):
        items = _by_id(index["items"])
        sfx = items["sfx:0:0"]
        assert sfx["kind"] == "sfx"
        assert sfx["scene_idx"] == 0
        assert sfx["sfx_index"] == 0
        assert sfx["canonical_path"] == "soundscape.scenes[0].sfx[0]"
        # Derived timing — boundary excludes offset; derived_start includes it.
        assert sfx["boundary_abs_ms"] == 1000
        assert sfx["offset_ms"] == -100
        assert sfx["derived_start_ms"] == 900

    def test_mints_music_and_ambience_ids(self, index: dict):
        items = _by_id(index["items"])
        assert items["music:0:0"]["canonical_path"] == "soundscape.scenes[0].music_cues[0]"
        assert items["music:0:0"]["kind"] == "music"
        assert items["music:0:0"]["movable"] is False
        assert items["ambience:0:0"]["canonical_path"] == "soundscape.scenes[0].ambience_layers[0]"
        assert items["ambience:0:0"]["movable"] is False

    def test_mints_dialogue_ids(self, index: dict):
        items = _by_id(index["items"])
        d = items["dialogue:s001_l002_dialogue"]
        assert d["kind"] == "dialogue"
        assert d["start_ms"] == 1000
        assert d["end_ms"] == 1800
        assert d["canonical_path"] is None  # dialogue is not in soundscape

    def test_second_scene_sfx_boundary(self, index: dict):
        items = _by_id(index["items"])
        sfx = items["sfx:1:0"]
        assert sfx["boundary_abs_ms"] == 3300  # scene 1 start
        assert sfx["derived_start_ms"] == 3500  # + offset 200

    def test_scene_and_line_anchors(self, index: dict):
        anchors = _by_id(index["anchors"], key="anchor_id")
        assert anchors["scene_start:0"]["time_ms"] == 0
        assert anchors["scene_end:0"]["time_ms"] == 1800
        assert anchors["scene_start:1"]["time_ms"] == 3300
        assert anchors["scene_end:1"]["time_ms"] == 4500
        assert anchors["line_start:s001_l002_dialogue"]["time_ms"] == 1000
        assert anchors["line_end:s001_l002_dialogue"]["time_ms"] == 1800
        assert anchors["sfx_start:0:0"]["time_ms"] == 900

    def test_missing_asset_timing_warns_not_crashes(self, index: dict):
        items = _by_id(index["items"])
        sfx = items["sfx:0:0"]
        # asset timing disabled → peak unknown, surfaced as a warning.
        assert sfx["asset_peak_ms"] is None
        assert any("asset" in w.lower() for w in sfx["warnings"])

    def test_index_is_read_only_metadata(self, index: dict):
        assert index["chapter_id"] == "ch01"
        assert index["read_only"] is True


# ---------------------------------------------------------------------------
# Line energy peak (stress proxy for "the giant laughed")
# ---------------------------------------------------------------------------


def _write_burst_stem(path: Path, burst_ms: int, total_ms: int = 1200) -> None:
    """A near-silent speech-band stem with a loud 1 kHz burst at burst_ms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total = int(_SR * total_ms / 1000)
    out = np.full(total, 1e-4, dtype=np.float32)  # tiny floor, not pure zero
    w = int(_SR * 120 / 1000)
    start = int(_SR * burst_ms / 1000) - w // 2
    t = np.arange(w) / _SR
    burst = (np.hanning(w) * np.sin(2 * math.pi * 1000 * t)).astype(np.float32)
    lo = max(0, start)
    out[lo:lo + w] = burst[: total - lo]
    _write_wav(path, out[np.newaxis, :], _SR)


class TestLineEnergyPeak:
    def test_peak_relative_to_stem_start(self, tmp_path: Path):
        p = tmp_path / "s001_l001_narration.wav"
        _write_burst_stem(p, burst_ms=400)
        res = compute_line_energy_peak(p)
        assert res is not None
        assert res["source"] in ("speech_band_rms", "energy_rms")
        assert abs(res["relative_ms"] - 400) <= 45
        assert 0.0 <= res["confidence"] <= 1.0

    def test_anchor_absolute_time(self, tmp_path: Path):
        stem = tmp_path / "s001_l002_dialogue.wav"
        _write_burst_stem(stem, burst_ms=400)
        clips = [AudioClip(source_path=stem, start_ms=2000, duration_ms=1200)]
        soundscape = Soundscape(chapter_id="ch01", scenes=[])
        index = assemble_index(
            "ch01", soundscape, clips,
            include_asset_timing=False, include_line_energy_peaks=True,
        )
        anchors = _by_id(index["anchors"], key="anchor_id")
        peak = anchors["line_energy_peak:s001_l002_dialogue"]
        assert peak["kind"] == "line_energy_peak"
        # absolute = clip start (2000) + relative peak (~400)
        assert abs(peak["time_ms"] - 2400) <= 45


class TestLineEnergyPeakUnderTrim:
    """When the mixer trims leading silence the rendered clip starts at
    clip.source_offset_ms into the file — the energy peak must be measured
    relative to the rendered (trimmed) start, not the raw file start."""

    def test_compute_respects_source_offset(self, tmp_path: Path):
        p = tmp_path / "s001_l001_narration.wav"
        _write_burst_stem(p, burst_ms=600, total_ms=1400)
        res = compute_line_energy_peak(p, source_offset_ms=200, duration_ms=1000)
        assert res is not None
        # File-relative peak 600 ms → rendered-relative 600 - 200 = 400 ms.
        assert abs(res["relative_ms"] - 400) <= 45

    def test_anchor_absolute_time_under_trim(self, tmp_path: Path):
        stem = tmp_path / "s001_l002_dialogue.wav"
        _write_burst_stem(stem, burst_ms=600, total_ms=1400)
        clips = [AudioClip(source_path=stem, start_ms=2000, duration_ms=1000,
                           source_offset_ms=200)]
        index = assemble_index(
            "ch01", Soundscape(chapter_id="ch01", scenes=[]), clips,
            include_asset_timing=False, include_line_energy_peaks=True,
        )
        anchors = _by_id(index["anchors"], key="anchor_id")
        peak = anchors["line_energy_peak:s001_l002_dialogue"]
        # 2000 + (600 - 200) = 2400 — NOT 2600 (the untrimmed over-estimate).
        assert abs(peak["time_ms"] - 2400) <= 45


class TestDurationFoldsMusicTail:
    def test_music_sting_extends_duration(self):
        clips = [AudioClip(source_path=Path("s001_l001_narration.wav"),
                           start_ms=0, duration_ms=1000)]
        soundscape = Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, music_cues=[MusicLayer(
                asset_id=None, description="sting", role="sting",
                duration_ms=3000)]),
        ])
        index = assemble_index(
            "ch01", soundscape, clips,
            include_asset_timing=False, include_line_energy_peaks=False,
        )
        # sting placed at scene_end (1000) + 3000 ms must extend the index extent.
        assert index["duration_ms"] >= 4000
