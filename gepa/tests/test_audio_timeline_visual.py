"""Tests for dramatis.audio.timeline_visual — agent-facing SVG render.

The visualization is a derived artifact, not a human DAW UI: it must show
the timeline structure (scenes, dialogue, SFX clips, music/ambience beds,
anchors, line-energy-peak markers) and the synthetic IDs an agent uses to
address items, plus any QA issues.
"""

from __future__ import annotations

from pathlib import Path

from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXAnchor,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
)
from dramatis.audio.timeline import AudioClip
from dramatis.audio.timeline_index import assemble_index
from dramatis.audio.timeline_visual import render_timeline_svg


def _index() -> dict:
    clips = [
        AudioClip(source_path=Path("s001_l001_narration.wav"), start_ms=0, duration_ms=1000),
        AudioClip(source_path=Path("s001_l002_dialogue.wav"), start_ms=1000, duration_ms=800),
    ]
    soundscape = Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0,
            sfx=[SFXEntry(
                asset_id="a-laugh", description="laugh", trigger="before_line",
                anchor=SFXAnchor(scene_idx=0, line_idx=1, line_type="DIALOGUE"),
                resolved_stem="s001_l002_dialogue", offset_ms=-100,
            )],
            music_cues=[MusicLayer(asset_id="a-m", description="bed", role="bed")],
            ambience_layers=[AmbienceLayer(asset_id="a-a", description="room")],
        ),
    ])
    return assemble_index(
        "ch01", soundscape, clips,
        include_asset_timing=False, include_line_energy_peaks=False,
    )


class TestRenderSvg:
    def test_returns_well_formed_svg(self):
        svg = render_timeline_svg(_index())
        assert svg.lstrip().startswith("<svg")
        assert svg.rstrip().endswith("</svg>")

    def test_includes_chapter_and_synthetic_ids(self):
        svg = render_timeline_svg(_index())
        assert "ch01" in svg
        assert "sfx:0:0" in svg
        assert "music:0:0" in svg
        assert "ambience:0:0" in svg

    def test_includes_line_energy_peak_marker(self):
        index = _index()
        index["anchors"].append({
            "anchor_id": "line_energy_peak:s001_l002_dialogue",
            "kind": "line_energy_peak",
            "line_id": "s001_l002_dialogue",
            "scene_idx": 0,
            "time_ms": 1400,
            "relative_ms": 400,
            "confidence": 0.9,
            "source": "speech_band_rms",
        })
        svg = render_timeline_svg(index)
        assert "energy" in svg.lower()

    def test_renders_issues_overlay(self):
        issues = [{
            "item_id": "sfx:0:0",
            "kind": "sfx_tail_overlaps_dialogue",
            "severity": 7,
            "time_ms": 1500,
            "description": "tail bleeds into next line",
        }]
        svg = render_timeline_svg(_index(), issues=issues)
        assert "sfx_tail_overlaps_dialogue" in svg

    def test_handles_empty_index(self):
        empty = {
            "chapter_id": "chX", "duration_ms": 0, "content_end_ms": 0,
            "scenes": [], "items": [], "anchors": [],
            "warnings": ["nothing here"],
        }
        svg = render_timeline_svg(empty)
        assert svg.lstrip().startswith("<svg")
        assert "chX" in svg
        assert "nothing here" in svg

    def test_escapes_xml_special_chars(self):
        index = _index()
        index["items"][0]["source_path"] = "a & b <weird>.wav"
        svg = render_timeline_svg(index)
        # raw ampersand/angle brackets must be escaped, not injected
        assert "a & b <weird>" not in svg
        assert "&amp;" in svg
