"""Tests for the SVG timeline visualization (dramatis.audio.timeline_visual)."""

from __future__ import annotations

from dramatis.audio.timeline_index import (
    DialogueLine,
    SceneBoundary,
    SoundscapeEntry,
    TimelineAnchor,
    TimelineIndex,
    TimelineRegion,
)
from dramatis.audio.timeline_visual import render_timeline_svg


def _sample_index() -> TimelineIndex:
    return TimelineIndex(
        chapter_id="ch01",
        duration_ms=5000,
        sample_rate=32_000,
        scenes=[
            SceneBoundary(scene_idx=0, scene_key="001", start_ms=0,
                          end_ms=1700, title="Rain & Tea"),
            SceneBoundary(scene_idx=1, scene_key="002", start_ms=3200,
                          end_ms=4400, title="Departure"),
        ],
        dialogue=[
            DialogueLine(line_id="dialogue:0:0", scene_idx=0, line_index=0,
                         character="Narrator", line_type="NARRATION",
                         text="A bell tolled.", start_ms=0, end_ms=900,
                         path="stems/ch01/s001_l001_narration.wav",
                         energy_peak_ms=420),
            DialogueLine(line_id="dialogue:0:1", scene_idx=0, line_index=1,
                         character="Alice", line_type="DIALOGUE",
                         text="Hello.", start_ms=900, end_ms=1700,
                         path="stems/ch01/s001_l002_dialogue.wav"),
        ],
        soundscape=[
            SoundscapeEntry(clip_id="sfx:0:0", kind="sfx", scene_idx=0, index=0,
                            asset_id="a1", category="at_scene_start",
                            description="bell", start_ms=0, duration_ms=500,
                            offset_ms=0, trigger="at_scene_start"),
            SoundscapeEntry(clip_id="music:0:0", kind="music", scene_idx=0,
                            index=0, asset_id="a2", category="bed",
                            description="piano", start_ms=0, duration_ms=1700,
                            role="bed"),
            SoundscapeEntry(clip_id="ambience:0:0", kind="ambience",
                            scene_idx=0, index=0, asset_id="a3",
                            category="ambience", description="rain",
                            start_ms=0, duration_ms=1700),
        ],
        anchors=[
            TimelineAnchor(anchor_id="energy_peak:0:0", kind="energy_peak",
                           time_ms=420, scene_idx=0, line_index=0),
        ],
        regions=[
            TimelineRegion(kind="foreground_dialogue", start_ms=0, end_ms=900,
                           severity="caution", reason="dialogue:0:0"),
        ],
        warnings=["scene 1 has no dialogue clips"],
    )


class TestRenderTimelineSvg:
    def test_renders_well_formed_svg(self):
        svg = render_timeline_svg(_sample_index())
        assert svg.startswith("<svg")
        assert svg.rstrip().endswith("</svg>")
        # Lane labels present.
        for label in ("Dialogue", "SFX", "Music", "Ambience"):
            assert label in svg
        # Synthetic ids surface as labels/tooltips.
        assert "sfx:0:0" in svg
        assert "music:0:0" in svg
        assert "dialogue:0:0" in svg
        # Energy-peak anchor is drawn.
        assert "energy_peak" in svg
        # Region tooltip present.
        assert "foreground_dialogue" in svg
        # Warning count surfaced.
        assert "warning" in svg

    def test_scene_titles_xml_escaped(self):
        index = _sample_index()
        index.scenes[0].title = "Rain & <Tea>"
        svg = render_timeline_svg(index)
        assert "Rain &amp; &lt;Tea&gt;" in svg
        assert "<Tea>" not in svg

    def test_empty_index_does_not_crash(self):
        svg = render_timeline_svg(TimelineIndex(chapter_id="ch01"))
        assert svg.startswith("<svg")
        assert svg.rstrip().endswith("</svg>")

    def test_unplaced_entries_skipped(self):
        index = _sample_index()
        index.soundscape.append(SoundscapeEntry(
            clip_id="sfx:1:0", kind="sfx", scene_idx=1, index=0,
            asset_id=None, category="at_scene_start", description="unplaced",
            start_ms=None, duration_ms=0,
        ))
        svg = render_timeline_svg(index)
        # Unresolved (start_ms None) clip is not drawn as a rect/tooltip.
        assert "sfx:1:0" not in svg
        # The placed ones still are.
        assert "sfx:0:0" in svg
