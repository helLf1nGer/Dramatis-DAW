"""Tests for dramatis.tools.timeline_ops — the agent-facing DAW surgery layer.

Covers: registry/contract sanity, the deterministic state-QA reviewer, the
unsupported tool×kind rejections (music/ambience/dialogue are NOT movable;
dialogue is read-only), and a full-workspace vertical slice including the
headline demo — landing a high-pitched laugh peak on the narrator's
stressed-laugh energy anchor via offset-relative-to-boundary alignment,
never an absolute start_ms.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from dramatis.assets.library import AssetLibrary, AssetMetadata
from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXAnchor,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
    load_soundscape,
    save_soundscape,
)
from dramatis.audio.timeline import _write_wav
from dramatis.runtime.registry import ToolRegistry
from dramatis.tools import timeline_ops as ops
from dramatis.tools.timeline_ops import register_timeline_tools, review_index
from dramatis.workspace.manager import ProductionWorkspace

_SR = 44100
_EXPECTED_TOOLS = {
    "build_timeline_index",
    "analyze_asset_timing",
    "render_timeline_visual",
    "set_timeline_item_gain",
    "move_sfx",
    "align_sfx_to_anchor",
    "set_sfx_fade_out",
    "adjust_music_duration_or_fades",
    "adjust_ambience_fades",
    "review_timeline_timing",
}
_READ_ONLY_TOOLS = {"analyze_asset_timing", "review_timeline_timing"}


# ---------------------------------------------------------------------------
# Synthetic-audio helpers
# ---------------------------------------------------------------------------


def _burst(freq: float, center_ms: int, width_ms: int, total_ms: int,
           amp: float = 0.9, floor: float = 1e-4) -> np.ndarray:
    total = int(_SR * total_ms / 1000)
    out = np.full(total, floor, dtype=np.float32)
    w = int(_SR * width_ms / 1000)
    start = int(_SR * center_ms / 1000) - w // 2
    t = np.arange(w) / _SR
    burst = (np.hanning(w) * np.sin(2 * math.pi * freq * t) * amp).astype(np.float32)
    lo = max(0, start)
    out[lo:lo + w] = burst[: total - lo]
    return out


def _write_stem(stems_dir: Path, label: str, mono: np.ndarray) -> None:
    stems_dir.mkdir(parents=True, exist_ok=True)
    _write_wav(stems_dir / f"{label}.wav", mono[np.newaxis, :], _SR)
    (stems_dir / f"{label}.meta").write_text("fp", encoding="utf-8")


def _add_asset(lib: AssetLibrary, ws_root: Path, asset_id: str, category: str,
               name: str, mono: np.ndarray) -> None:
    audio_path = ws_root / "tmp_audio" / f"{asset_id}.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(audio_path, mono[np.newaxis, :], _SR)
    lib.add(
        AssetMetadata(
            id=asset_id, category=category, name=name,
            source="user", license="CC0", file_path="",
        ),
        audio_path=audio_path,
    )


@pytest.fixture
def ws(tmp_path: Path) -> ProductionWorkspace:
    """A workspace with two dialogue stems, a high-pitched laugh SFX,
    a music bed, and an ambience layer — enough for the full slice."""
    workspace = ProductionWorkspace.create(tmp_path, "novel")
    stems_dir = workspace.root / "stems" / "ch01"
    # Narrator line "the giant laughed" — speech-band stress peak ~700 ms.
    _write_stem(stems_dir, "s001_l001_narration",
                _burst(1000, center_ms=700, width_ms=160, total_ms=1500))
    # A following dialogue line.
    _write_stem(stems_dir, "s001_l002_dialogue",
                _burst(500, center_ms=400, width_ms=160, total_ms=800))

    lib = AssetLibrary(workspace.root)
    try:
        # Laugh asset: high-band shriek peak ~620 ms over a low bed.
        laugh = (_burst(6000, center_ms=620, width_ms=120, total_ms=1800, amp=0.8)
                 + _burst(120, center_ms=300, width_ms=200, total_ms=1800, amp=0.25))
        _add_asset(lib, workspace.root, "a-laugh", "LAUGH",
                   "high pitched laugh shriek", laugh)
        _add_asset(lib, workspace.root, "a-music", "MUSIC", "tense bed",
                   _burst(220, 500, 400, 2000, amp=0.3))
        _add_asset(lib, workspace.root, "a-amb", "AMBIENCE", "room tone",
                   _burst(150, 500, 400, 2000, amp=0.2))
    finally:
        lib.close()

    soundscape = Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0,
            sfx=[SFXEntry(
                asset_id="a-laugh",
                description="high-pitched laugh as the giant laughs",
                trigger="before_line",
                anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="NARRATION"),
                resolved_stem="s001_l001_narration",
                offset_ms=0,
                gain_db=-9.0,
                fade_out_ms=400,
            )],
            music_cues=[MusicLayer(asset_id="a-music", description="bed",
                                   role="bed", gain_db=-22.0)],
            ambience_layers=[AmbienceLayer(asset_id="a-amb", description="room",
                                           gain_db=-18.0)],
        ),
    ])
    save_soundscape(workspace.root, soundscape)
    return workspace


def _soundscape_text(ws: ProductionWorkspace) -> str:
    return (ws.root / "soundscape" / "ch01" / "soundscape.json").read_text()


# ---------------------------------------------------------------------------
# Registry / contract
# ---------------------------------------------------------------------------


class TestRegistryContract:
    def test_all_tools_registered_with_sane_metadata(self, ws):
        registry = ToolRegistry()
        register_timeline_tools(registry, ws)
        names = set(registry.tool_names)
        assert _EXPECTED_TOOLS <= names

        for schema in registry.schemas():
            if schema["name"] in _EXPECTED_TOOLS:
                assert isinstance(schema["parameters"], dict)
                assert "properties" in schema["parameters"]

    def test_cost_and_parallel_flags(self, ws):
        registry = ToolRegistry()
        register_timeline_tools(registry, ws)
        for name in _EXPECTED_TOOLS:
            reg = registry._tools[name]
            # No timeline tool spends money — none are 'expensive'.
            assert reg.spec.expensive is False
            # Read-only tools may run concurrently; mutations may not.
            assert reg.spec.parallel_safe is (name in _READ_ONLY_TOOLS)


# ---------------------------------------------------------------------------
# Deterministic state QA (pure)
# ---------------------------------------------------------------------------


class TestReviewIndexPure:
    def _index(self, items, content_end_ms=2000):
        return {
            "chapter_id": "ch01", "duration_ms": content_end_ms,
            "content_end_ms": content_end_ms, "scenes": [], "items": items,
            "anchors": [], "warnings": [],
        }

    def test_flags_sfx_beyond_chapter_end(self):
        idx = self._index([
            {"item_id": "sfx:0:0", "kind": "sfx", "scene_idx": 0,
             "derived_start_ms": 5000, "duration_ms": 500, "derived_peak_ms": 5200,
             "tail_ms": 5400, "gain_db": -9, "warnings": []},
        ], content_end_ms=2000)
        report = review_index(idx)
        kinds = {i["kind"] for i in report["issues"]}
        assert "sfx_after_chapter_end" in kinds

    def test_flags_sfx_overlapping_dialogue_loud(self):
        idx = self._index([
            {"item_id": "dialogue:s001_l001_narration", "kind": "dialogue",
             "scene_idx": 0, "start_ms": 0, "end_ms": 1500, "duration_ms": 1500,
             "warnings": []},
            {"item_id": "sfx:0:0", "kind": "sfx", "scene_idx": 0,
             "derived_start_ms": 300, "duration_ms": 900, "derived_peak_ms": 600,
             "tail_ms": 1200, "gain_db": -3.0, "warnings": []},
        ])
        report = review_index(idx)
        kinds = {i["kind"] for i in report["issues"]}
        assert "sfx_overlaps_dialogue" in kinds

    def test_flags_high_band_unavailable_for_high_pitched(self):
        idx = self._index([
            {"item_id": "sfx:0:0", "kind": "sfx", "scene_idx": 0,
             "derived_start_ms": 100, "duration_ms": 500, "derived_peak_ms": 200,
             "tail_ms": 400, "gain_db": -9, "asset_peak_kind": "broad_abs",
             "warnings": ["high-pitched category prefers high_band peak, but it "
                          "is unavailable; falling back to broad peak"]},
        ])
        report = review_index(idx)
        kinds = {i["kind"] for i in report["issues"]}
        assert "sfx_high_band_unavailable" in kinds

    def test_flags_unresolved_boundary(self):
        idx = self._index([
            {"item_id": "sfx:0:0", "kind": "sfx", "scene_idx": 0,
             "derived_start_ms": None, "duration_ms": None,
             "derived_peak_ms": None, "tail_ms": None, "gain_db": -9,
             "warnings": ["could not resolve scene/line boundary"]},
        ])
        report = review_index(idx)
        kinds = {i["kind"] for i in report["issues"]}
        assert "sfx_unresolved_boundary" in kinds

    def test_flags_unity_gain_beds(self):
        # 0.0 dB (unity) is the loudest in-range value — must not be skipped.
        idx = self._index([
            {"item_id": "music:0:0", "kind": "music", "scene_idx": 0,
             "derived_start_ms": 0, "gain_db": 0.0, "warnings": []},
            {"item_id": "ambience:0:0", "kind": "ambience", "scene_idx": 0,
             "derived_start_ms": 0, "gain_db": 0.0, "warnings": []},
        ])
        kinds = {i["kind"] for i in review_index(idx)["issues"]}
        assert "music_gain_loud" in kinds
        assert "ambience_gain_loud" in kinds

    def test_clean_index_no_issues(self):
        idx = self._index([
            {"item_id": "sfx:0:0", "kind": "sfx", "scene_idx": 0,
             "derived_start_ms": 100, "duration_ms": 300, "derived_peak_ms": 200,
             "tail_ms": 380, "gain_db": -12, "asset_peak_kind": "high_band",
             "asset_peak_ms": 100, "warnings": []},
        ])
        report = review_index(idx)
        assert report["issues"] == []
        assert report["summary"]["issue_count"] == 0


# ---------------------------------------------------------------------------
# Unsupported tool × kind — must reject clearly, never silently no-op
# ---------------------------------------------------------------------------


@pytest.fixture
def ss_only(tmp_path: Path) -> ProductionWorkspace:
    """Workspace with just a soundscape (sfx+music+ambience) — no stems."""
    workspace = ProductionWorkspace.create(tmp_path, "novel")
    soundscape = Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0,
            sfx=[SFXEntry(description="x", trigger="at_scene_start", gain_db=-9.0)],
            music_cues=[MusicLayer(description="bed", role="bed", gain_db=-22.0)],
            ambience_layers=[AmbienceLayer(description="room", gain_db=-18.0)],
        ),
    ])
    save_soundscape(workspace.root, soundscape)
    return workspace


class TestUnsupportedRejections:
    async def test_move_music_rejects(self, ss_only):
        res = await ops.make_move_sfx(ss_only)(
            ops.MoveSfxInput(chapter_id="ch01", sfx_id="music:0:0", delta_ms=100),
        )
        assert res.error is not None
        assert "music:0:0" in res.error

    async def test_move_ambience_rejects(self, ss_only):
        res = await ops.make_move_sfx(ss_only)(
            ops.MoveSfxInput(chapter_id="ch01", sfx_id="ambience:0:0", delta_ms=100),
        )
        assert res.error is not None

    async def test_move_dialogue_rejects(self, ss_only):
        res = await ops.make_move_sfx(ss_only)(
            ops.MoveSfxInput(chapter_id="ch01",
                             sfx_id="dialogue:s001_l001_narration", delta_ms=100),
        )
        assert res.error is not None

    async def test_gain_on_dialogue_rejects(self, ss_only):
        res = await ops.make_set_timeline_item_gain(ss_only)(
            ops.SetTimelineItemGainInput(
                chapter_id="ch01", item_id="dialogue:s001_l001_narration",
                gain_db=-3.0),
        )
        assert res.error is not None
        assert "dialogue" in res.error.lower()

    async def test_gain_on_sfx_music_ambience_work(self, ss_only):
        for item_id in ("sfx:0:0", "music:0:0", "ambience:0:0"):
            res = await ops.make_set_timeline_item_gain(ss_only)(
                ops.SetTimelineItemGainInput(
                    chapter_id="ch01", item_id=item_id, gain_db=-14.0),
            )
            assert res.error is None, f"{item_id}: {res.error}"
        sc = load_soundscape(ss_only.root, "ch01")
        scene = sc.scenes[0]
        assert scene.sfx[0].gain_db == -14.0
        assert scene.resolved_music_cues()[0].gain_db == -14.0
        assert scene.resolved_ambience_layers()[0].gain_db == -14.0

    async def test_gain_out_of_range_rejects(self, ss_only):
        res = await ops.make_set_timeline_item_gain(ss_only)(
            ops.SetTimelineItemGainInput(chapter_id="ch01", item_id="sfx:0:0",
                                         gain_db=99.0),
        )
        assert res.error is not None

    async def test_adjust_music_rejects_non_music(self, ss_only):
        res = await ops.make_adjust_music_duration_or_fades(ss_only)(
            ops.AdjustMusicInput(chapter_id="ch01", music_id="sfx:0:0",
                                 fade_in_ms=1000),
        )
        assert res.error is not None


# ---------------------------------------------------------------------------
# Full vertical slice (stems + assets + soundscape on disk)
# ---------------------------------------------------------------------------


class TestFullSlice:
    async def test_build_timeline_index_writes_and_summarizes(self, ws):
        res = await ops.make_build_timeline_index(ws)(
            ops.BuildTimelineIndexInput(chapter_id="ch01"),
        )
        assert res.error is None, res.error
        out = ws.root / "timeline" / "ch01" / "timeline_index.json"
        assert out.exists()
        index = json.loads(out.read_text())
        assert index["read_only"] is True
        kinds = [it["kind"] for it in index["items"]]
        assert kinds.count("sfx") == 1
        assert kinds.count("music") == 1
        assert kinds.count("ambience") == 1
        assert kinds.count("dialogue") == 2
        anchor_ids = {a["anchor_id"] for a in index["anchors"]}
        assert "line_energy_peak:s001_l001_narration" in anchor_ids

    async def test_analyze_asset_timing_tool(self, ws):
        res = await ops.make_analyze_asset_timing(ws)(
            ops.AnalyzeAssetTimingInput(asset_id_or_path="a-laugh"),
        )
        assert res.error is None, res.error
        assert "high_band" in (res.rich or res.concise)

    async def test_align_laugh_to_narrator_energy_peak(self, ws):
        """Headline demo: land the laugh's peak on the narrator's stressed
        laugh — via offset relative to boundary, never absolute start_ms."""
        # Discover the target anchor time from the freshly built index.
        index_res = await ops.make_build_timeline_index(ws)(
            ops.BuildTimelineIndexInput(chapter_id="ch01"),
        )
        assert index_res.error is None
        index = json.loads(
            (ws.root / "timeline" / "ch01" / "timeline_index.json").read_text(),
        )
        target = next(a for a in index["anchors"]
                      if a["anchor_id"] == "line_energy_peak:s001_l001_narration")

        before = load_soundscape(ws.root, "ch01").scenes[0].sfx[0].offset_ms
        res = await ops.make_align_sfx_to_anchor(ws)(
            ops.AlignSfxToAnchorInput(
                chapter_id="ch01", sfx_id="sfx:0:0",
                target_anchor_id="line_energy_peak:s001_l001_narration",
                peak_kind="preferred",
            ),
        )
        assert res.error is None, res.error

        # Canonical offset_ms changed; NO absolute start_ms was written.
        after = load_soundscape(ws.root, "ch01").scenes[0].sfx[0].offset_ms
        assert after != before
        assert "start_ms" not in _soundscape_text(ws)

        # The formula lands the chosen peak exactly on the target anchor.
        # Re-derive from the report's own numbers (the contract surface).
        payload = json.loads(res.rich)
        assert payload["chosen_peak_kind"] == "high_band"
        assert payload["new_offset_ms"] == (
            payload["target_anchor_abs_ms"]
            - payload["chosen_asset_peak_ms"]
            - payload["boundary_abs_ms"]
        )
        assert abs(payload["expected_new_peak_ms"] - target["time_ms"]) <= 1

    async def test_align_with_requested_offset_lands_before_target(self, ws):
        res = await ops.make_align_sfx_to_anchor(ws)(
            ops.AlignSfxToAnchorInput(
                chapter_id="ch01", sfx_id="sfx:0:0",
                target_anchor_id="line_energy_peak:s001_l001_narration",
                peak_kind="preferred", offset_ms=-50,
            ),
        )
        assert res.error is None, res.error
        payload = json.loads(res.rich)
        assert payload["expected_new_peak_ms"] == (
            payload["target_anchor_abs_ms"] - 50
        )

    async def test_move_sfx_increments_offset(self, ws):
        before = load_soundscape(ws.root, "ch01").scenes[0].sfx[0].offset_ms
        res = await ops.make_move_sfx(ws)(
            ops.MoveSfxInput(chapter_id="ch01", sfx_id="sfx:0:0", delta_ms=150),
        )
        assert res.error is None, res.error
        after = load_soundscape(ws.root, "ch01").scenes[0].sfx[0].offset_ms
        assert after == before + 150

    async def test_set_sfx_fade_out(self, ws):
        res = await ops.make_set_sfx_fade_out(ws)(
            ops.SetSfxFadeOutInput(chapter_id="ch01", sfx_id="sfx:0:0",
                                   fade_out_ms=800),
        )
        assert res.error is None, res.error
        assert load_soundscape(ws.root, "ch01").scenes[0].sfx[0].fade_out_ms == 800

    async def test_adjust_music_fields(self, ws):
        res = await ops.make_adjust_music_duration_or_fades(ws)(
            ops.AdjustMusicInput(chapter_id="ch01", music_id="music:0:0",
                                 fade_in_ms=4000, duration_ms=12000),
        )
        assert res.error is None, res.error
        cue = load_soundscape(ws.root, "ch01").scenes[0].resolved_music_cues()[0]
        assert cue.fade_in_ms == 4000
        assert cue.duration_ms == 12000

    async def test_adjust_ambience_fades(self, ws):
        res = await ops.make_adjust_ambience_fades(ws)(
            ops.AdjustAmbienceFadesInput(chapter_id="ch01", ambience_id="ambience:0:0",
                                         fade_in_ms=1500, fade_out_ms=2500),
        )
        assert res.error is None, res.error
        layer = load_soundscape(ws.root, "ch01").scenes[0].resolved_ambience_layers()[0]
        assert layer.fade_in_ms == 1500
        assert layer.fade_out_ms == 2500

    async def test_render_timeline_visual_writes_svg(self, ws):
        res = await ops.make_render_timeline_visual(ws)(
            ops.RenderTimelineVisualInput(chapter_id="ch01"),
        )
        assert res.error is None, res.error
        svg = ws.root / "timeline" / "ch01" / "timeline.svg"
        assert svg.exists()
        assert svg.read_text().lstrip().startswith("<svg")

    async def test_review_timeline_timing_returns_structured(self, ws):
        res = await ops.make_review_timeline_timing(ws)(
            ops.ReviewTimelineTimingInput(chapter_id="ch01"),
        )
        assert res.error is None, res.error
        payload = json.loads(res.rich)
        assert "issues" in payload
        assert "summary" in payload


class TestAlignPreferredFallbackWarning:
    """peak_kind='preferred' on a high-pitched asset with no usable high
    band must SURFACE the high_band→broad downgrade in the result warnings,
    not just silently report broad_abs."""

    @pytest.fixture
    def ws_low_sr_laugh(self, tmp_path: Path) -> ProductionWorkspace:
        workspace = ProductionWorkspace.create(tmp_path, "novel")
        stems_dir = workspace.root / "stems" / "ch01"
        _write_stem(stems_dir, "s001_l001_narration",
                    _burst(1000, center_ms=700, width_ms=160, total_ms=1500))
        # A "shriek" asset at 4 kHz → Nyquist 2 kHz → no usable high band.
        lib = AssetLibrary(workspace.root)
        try:
            sr_low = 4000
            total = int(sr_low * 0.9)
            t = np.arange(total) / sr_low
            laugh = (0.7 * np.sin(2 * math.pi * 800 * t)).astype(np.float32)
            audio_path = workspace.root / "tmp_audio" / "a-shriek.wav"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            _write_wav(audio_path, laugh[np.newaxis, :], sr_low)
            lib.add(
                AssetMetadata(id="a-shriek", category="VOCAL", name="shriek scream",
                              source="user", license="CC0", file_path=""),
                audio_path=audio_path,
            )
        finally:
            lib.close()
        soundscape = Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, sfx=[SFXEntry(
                asset_id="a-shriek", description="shriek scream",
                trigger="before_line",
                anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="NARRATION"),
                resolved_stem="s001_l001_narration", offset_ms=0, gain_db=-9.0)]),
        ])
        save_soundscape(workspace.root, soundscape)
        return workspace

    async def test_preferred_surfaces_high_band_fallback(self, ws_low_sr_laugh):
        res = await ops.make_align_sfx_to_anchor(ws_low_sr_laugh)(
            ops.AlignSfxToAnchorInput(
                chapter_id="ch01", sfx_id="sfx:0:0",
                target_anchor_id="line_energy_peak:s001_l001_narration",
                peak_kind="preferred"),
        )
        assert res.error is None, res.error
        payload = json.loads(res.rich)
        assert payload["chosen_peak_kind"] == "broad_abs"
        assert any("high" in w.lower() for w in payload["warnings"]), payload["warnings"]
