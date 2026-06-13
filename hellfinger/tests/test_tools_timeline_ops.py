"""Tests for the Timeline Surgeon tools (dramatis.tools.timeline_ops).

Builds a real on-disk chapter (stems + manifest + registered assets +
soundscape) and drives the tools through the registry's execute() path so
input validation + dispatch are exercised exactly as in production.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydub.generators import Sine

from dramatis.assets.library import AssetLibrary, AssetMetadata, generate_asset_id
from dramatis.audio.asset_timing import analyze_asset_timing
from dramatis.audio.inventory import Manifest, ManifestItem, write_manifest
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
from dramatis.core.models import ToolCallRequest
from dramatis.runtime.registry import ToolRegistry
from dramatis.tools.timeline_ops import (
    TimelineIdError,
    register_timeline_tools,
    resolve_timeline_id,
)
from dramatis.workspace.manager import ProductionWorkspace

_SR = 32_000

_TIMELINE_TOOLS = {
    "build_timeline_index": True,
    "analyze_asset_timing": True,
    "render_timeline_visual": False,
    "align_timeline_clip": False,
    "move_timeline_clip": False,
    "trim_timeline_clip": False,
    "set_timeline_clip_gain": False,
    "review_timeline_timing": True,
}


# ---------------------------------------------------------------------------
# Chapter builders
# ---------------------------------------------------------------------------


def _tone_stem(path: Path, duration_ms: int, freq: int = 440) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Sine(freq, sample_rate=_SR).to_audio_segment(duration=duration_ms).export(
        str(path), format="wav",
    )


def _syllabic_stem(path: Path, duration_ms: int = 700) -> None:
    n = int(_SR * duration_ms / 1000)
    t = np.arange(n) / _SR
    sig = np.zeros(n, dtype=np.float32)
    for center in (0.15, 0.4, 0.6):
        env = np.exp(-0.5 * ((t - center) / 0.03) ** 2)
        sig += (0.5 * env * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    _write_wav(path, sig, _SR)


def _peak_asset_wav(path: Path, peak_ms: int = 250, total_ms: int = 500) -> None:
    n = int(_SR * total_ms / 1000)
    t = np.arange(n) / _SR
    env = np.exp(-0.5 * ((t - peak_ms / 1000.0) / 0.03) ** 2)
    sig = (0.8 * env * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    _write_wav(path, sig, _SR)


def _register(lib: AssetLibrary, ws_root: Path, category: str,
              wav: Path) -> str:
    asset_id = generate_asset_id()
    meta = AssetMetadata(
        id=asset_id, category=category, name=category.lower(),
        source="user", license="CC0", file_path="",
    )
    lib.add(meta, audio_path=wav)
    return asset_id


def _build_chapter(ws: ProductionWorkspace) -> dict:
    stems_dir = ws.root / "stems" / "ch01"
    _syllabic_stem(stems_dir / "s001_l001_dialogue.wav", 700)
    _tone_stem(stems_dir / "s001_l002_dialogue.wav", 800)
    write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
        ManifestItem(
            stem_label="s001_l001_dialogue", line_type="DIALOGUE",
            character="Alice", scene_idx=0, start_line_idx=0, end_line_idx=1,
            provider="t", voice_id="v1", text="Ha ha ha.", fingerprint="f1",
        ),
        ManifestItem(
            stem_label="s001_l002_dialogue", line_type="DIALOGUE",
            character="Bob", scene_idx=0, start_line_idx=1, end_line_idx=2,
            provider="t", voice_id="v2", text="Indeed.", fingerprint="f2",
        ),
    ]))

    tmp = ws.root / "tmp_audio"
    tmp.mkdir(parents=True, exist_ok=True)
    _peak_asset_wav(tmp / "sfx.wav", peak_ms=250, total_ms=500)
    _tone_stem(tmp / "music.wav", 500, freq=660)
    _tone_stem(tmp / "amb.wav", 500, freq=220)

    lib = AssetLibrary(ws.root)
    try:
        sfx_id = _register(lib, ws.root, "SFX", tmp / "sfx.wav")
        mus_id = _register(lib, ws.root, "MUSIC", tmp / "music.wav")
        amb_id = _register(lib, ws.root, "AMBIENCE", tmp / "amb.wav")
    finally:
        lib.close()

    save_soundscape(ws.root, Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0,
            title="Parlor",
            ambience_layers=[AmbienceLayer(asset_id=amb_id, description="rain")],
            music_cues=[MusicLayer(
                asset_id=mus_id, description="closing sting",
                role="sting", duration_ms=400)],
            sfx=[
                SFXEntry(
                    asset_id=sfx_id, description="a laugh",
                    trigger="before_line",
                    anchor=SFXAnchor(scene_idx=0, line_idx=1,
                                     line_type="DIALOGUE"),
                    resolved_stem="s001_l002_dialogue",
                ),
                SFXEntry(
                    asset_id=sfx_id, description="a thud",
                    trigger="at_scene_end",
                ),
            ],
        ),
    ]))
    return {"sfx": sfx_id, "music": mus_id, "amb": amb_id}


def _music_chapter(tmp_path: Path, cue: MusicLayer):
    """A minimal 1-line chapter carrying a single given music cue + registry."""
    ws = ProductionWorkspace.create(tmp_path, "m")
    stems = ws.root / "stems" / "ch01"
    _tone_stem(stems / "s001_l001_dialogue.wav", 600)
    write_manifest(stems, Manifest(chapter_id="ch01", items=[
        ManifestItem(stem_label="s001_l001_dialogue", line_type="DIALOGUE",
                     scene_idx=0, start_line_idx=0, end_line_idx=1, provider="t",
                     voice_id="v", text="x", fingerprint="f"),
    ]))
    lib = AssetLibrary(ws.root)
    try:
        tmp = ws.root / "tmp_audio"
        tmp.mkdir(parents=True, exist_ok=True)
        _tone_stem(tmp / "m.wav", 500, freq=440)
        cue.asset_id = _register(lib, ws.root, "MUSIC", tmp / "m.wav")
    finally:
        lib.close()
    save_soundscape(ws.root, Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(scene_idx=0, music_cues=[cue]),
    ]))
    reg = ToolRegistry()
    register_timeline_tools(reg, ws)
    return ws, reg


@pytest.fixture
def ws(tmp_path: Path) -> ProductionWorkspace:
    workspace = ProductionWorkspace.create(tmp_path, "test-novel")
    _build_chapter(workspace)
    return workspace


@pytest.fixture
def registry(ws: ProductionWorkspace) -> ToolRegistry:
    reg = ToolRegistry()
    register_timeline_tools(reg, ws)
    return reg


async def _run(registry: ToolRegistry, name: str, **arguments):
    return await registry.execute(
        ToolCallRequest(id="c1", name=name, arguments=arguments),
    )


# ---------------------------------------------------------------------------
# resolve_timeline_id
# ---------------------------------------------------------------------------


class TestResolveTimelineId:
    def _ss(self) -> Soundscape:
        return Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(
                scene_idx=0,
                ambience_layers=[AmbienceLayer(asset_id="a", description="x")],
                music_cues=[MusicLayer(asset_id="m", description="y")],
                sfx=[SFXEntry(asset_id="s", description="z",
                              trigger="at_scene_start")],
            ),
        ])

    def test_round_trips_each_kind_to_live_entry(self):
        ss = self._ss()
        for clip_id, attr in (
            ("sfx:0:0", "sfx"),
            ("music:0:0", "music_cues"),
            ("ambience:0:0", "ambience_layers"),
        ):
            kind, scene_idx, index, entry = resolve_timeline_id(ss, clip_id)
            assert (scene_idx, index) == (0, 0)
            # Identity: the live list element, not a copy.
            assert entry is getattr(ss.scenes[0], attr)[index]

    def test_legacy_only_music_is_lifted_and_persists(self, tmp_path: Path):
        scene = SoundscapeScene(scene_idx=0)
        scene.music = MusicLayer(asset_id="m", description="legacy bed",
                                 role="bed")
        ss = Soundscape(chapter_id="ch01", scenes=[scene])
        kind, _si, _idx, entry = resolve_timeline_id(ss, "music:0:0")
        assert kind == "music"
        # Lifted into the live list field the renderer mutates.
        assert ss.scenes[0].music_cues and ss.scenes[0].music_cues[0] is entry
        entry.gain_db = -30.0
        save_soundscape(tmp_path, ss)
        reloaded = load_soundscape(tmp_path, "ch01")
        assert reloaded.scenes[0].music_cues[0].gain_db == -30.0

    @pytest.mark.parametrize("bad", [
        "sfx:0", "sfx:0:0:0", "bogus:0:0", "sfx:x:0",
        "sfx:9:0", "sfx:0:9", "dialogue:0:0",
    ])
    def test_rejects_bad_ids(self, bad: str):
        with pytest.raises(TimelineIdError):
            resolve_timeline_id(self._ss(), bad)


# ---------------------------------------------------------------------------
# align_timeline_clip
# ---------------------------------------------------------------------------


class TestAlign:
    async def test_offset_math_with_nonzero_boundary(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        # SFX sfx:0:0 is before_line at line 1 → boundary = 700 ms (≠ 0).
        # Align its peak to line_end:0:1 (= 700 + 800 = 1500 ms).
        timing = await analyze_asset_timing(
            ws.root / "tmp_audio" / "sfx.wav",
        )
        boundary, target = 700, 1500
        expected_offset = target - timing.peak_ms - boundary

        result = await _run(
            registry, "align_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", anchor_id="line_end:0:1",
            alignment="asset_peak_to_anchor",
        )
        assert result.error is None, result.error
        payload = json.loads(result.rich)
        assert payload["old_offset_ms"] == 0
        assert payload["new_offset_ms"] == expected_offset
        assert payload["resolved_old_start_ms"] == boundary
        assert payload["resolved_new_start_ms"] == boundary + expected_offset
        assert payload["target_anchor_ms"] == target
        # The peak lands exactly on the anchor.
        assert payload["resolved_new_start_ms"] + timing.peak_ms == target

        # Persisted to the live entry in soundscape.json.
        reloaded = load_soundscape(ws.root, "ch01")
        assert reloaded.scenes[0].sfx[0].offset_ms == expected_offset

    @pytest.mark.parametrize("clip_id", ["music:0:0", "ambience:0:0"])
    async def test_rejects_non_sfx(self, registry: ToolRegistry, clip_id: str):
        result = await _run(
            registry, "align_timeline_clip", chapter_id="ch01",
            clip_id=clip_id, anchor_id="scene_start:0",
            alignment="asset_start_to_anchor",
        )
        assert result.error is not None
        assert clip_id.split(":")[0] in result.error

    async def test_word_anchor_degrades_to_energy_peak(
        self, registry: ToolRegistry,
    ):
        # line 0 is syllabic → energy_peak:0:0 exists. A word: anchor must
        # degrade to it with a visible warning, never claim word alignment.
        result = await _run(
            registry, "align_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", anchor_id="word:0:0",
            alignment="asset_start_to_anchor",
        )
        assert result.error is None, result.error
        assert "energy_peak" in result.concise


# ---------------------------------------------------------------------------
# move_timeline_clip
# ---------------------------------------------------------------------------


class TestMove:
    async def test_nudge(self, ws: ProductionWorkspace, registry: ToolRegistry):
        result = await _run(
            registry, "move_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", delta_ms=100,
        )
        assert result.error is None, result.error
        payload = json.loads(result.rich)
        assert payload["new_offset_ms"] == 100
        assert payload["resolved_new_start_ms"] == 800  # boundary 700 + 100
        assert load_soundscape(ws.root, "ch01").scenes[0].sfx[0].offset_ms == 100

    async def test_clamps_resolved_start_to_zero(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(
            registry, "move_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", delta_ms=-100_000,
        )
        assert result.error is None, result.error
        payload = json.loads(result.rich)
        # Offset clamped against the boundary so resolved start == 0.
        assert payload["new_offset_ms"] == -700
        assert payload["resolved_new_start_ms"] == 0
        assert any("clamp" in w for w in payload["warnings"])

    @pytest.mark.parametrize("clip_id", [
        "music:0:0", "ambience:0:0", "dialogue:0:0",
    ])
    async def test_rejects_non_sfx(self, registry: ToolRegistry, clip_id: str):
        result = await _run(
            registry, "move_timeline_clip", chapter_id="ch01",
            clip_id=clip_id, delta_ms=50,
        )
        assert result.error is not None


# ---------------------------------------------------------------------------
# trim_timeline_clip
# ---------------------------------------------------------------------------


class TestTrim:
    async def test_rejects_sfx_start_trim(self, registry: ToolRegistry):
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", start_trim_ms=100,
        )
        assert result.error is not None
        assert "no duration_ms" in result.error

    async def test_sfx_fade_out_only(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="sfx:0:0", fade_out_ms=300,
        )
        assert result.error is None, result.error
        assert load_soundscape(ws.root, "ch01").scenes[0].sfx[0].fade_out_ms == 300

    async def test_music_duration_trim(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        # sting duration_ms 400 → end_trim 100 → 300.
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="music:0:0", end_trim_ms=100,
        )
        assert result.error is None, result.error
        assert load_soundscape(ws.root, "ch01").scenes[0].music_cues[0].duration_ms == 300

    async def test_ambience_rejects_start_trim(self, registry: ToolRegistry):
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="ambience:0:0", end_trim_ms=50,
        )
        assert result.error is not None
        assert "continuous bed" in result.error

    async def test_ambience_fade_in_settable(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="ambience:0:0", fade_in_ms=1500,
        )
        assert result.error is None, result.error
        amb = load_soundscape(ws.root, "ch01").scenes[0].ambience_layers[0]
        assert amb.fade_in_ms == 1500

    async def test_music_fade_in_settable(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(
            registry, "trim_timeline_clip", chapter_id="ch01",
            clip_id="music:0:0", fade_in_ms=600,
        )
        assert result.error is None, result.error
        cue = load_soundscape(ws.root, "ch01").scenes[0].music_cues[0]
        assert cue.fade_in_ms == 600

    async def test_rejects_bed_duration_trim(self, tmp_path: Path):
        _ws, reg = _music_chapter(tmp_path, MusicLayer(description="bed", role="bed"))
        result = await _run(reg, "trim_timeline_clip", chapter_id="ch01",
                            clip_id="music:0:0", end_trim_ms=100)
        assert result.error is not None
        assert "bed duration is derived" in result.error

    async def test_fade_only_preserves_natural_length(self, tmp_path: Path):
        # A natural-length one-shot (duration_ms=0) edited with a fade only must
        # keep the 0 sentinel, not freeze to the asset's full length.
        ws, reg = _music_chapter(
            tmp_path, MusicLayer(description="intro", role="intro", duration_ms=0),
        )
        result = await _run(reg, "trim_timeline_clip", chapter_id="ch01",
                            clip_id="music:0:0", fade_out_ms=200)
        assert result.error is None, result.error
        cue = load_soundscape(ws.root, "ch01").scenes[0].music_cues[0]
        assert cue.duration_ms == 0
        assert cue.fade_out_ms == 200


# ---------------------------------------------------------------------------
# set_timeline_clip_gain
# ---------------------------------------------------------------------------


class TestSetGain:
    @pytest.mark.parametrize("clip_id", [
        "sfx:0:0", "music:0:0", "ambience:0:0",
    ])
    async def test_sets_gain_each_kind(
        self, ws: ProductionWorkspace, registry: ToolRegistry, clip_id: str,
    ):
        result = await _run(
            registry, "set_timeline_clip_gain", chapter_id="ch01",
            clip_id=clip_id, gain_db=-15.0,
        )
        assert result.error is None, result.error

    async def test_rejects_dialogue(self, registry: ToolRegistry):
        result = await _run(
            registry, "set_timeline_clip_gain", chapter_id="ch01",
            clip_id="dialogue:0:0", gain_db=-10.0,
        )
        assert result.error is not None

    @pytest.mark.parametrize("gain", [10.0, -60.0])
    async def test_rejects_out_of_range(
        self, registry: ToolRegistry, gain: float,
    ):
        result = await _run(
            registry, "set_timeline_clip_gain", chapter_id="ch01",
            clip_id="sfx:0:0", gain_db=gain,
        )
        assert result.error is not None
        assert "out of range" in result.error


# ---------------------------------------------------------------------------
# review_timeline_timing
# ---------------------------------------------------------------------------


class TestReview:
    async def test_flags_issues_with_suggested_ops(self, registry: ToolRegistry):
        result = await _run(
            registry, "review_timeline_timing", chapter_id="ch01",
        )
        assert result.error is None, result.error
        rich = result.rich

        # sfx:0:1 (at_scene_end, 500 ms asset) dangles past the last line.
        assert "clip_beyond_chapter_end" in rich
        assert "sfx:0:1" in rich
        # sfx:0:0 (before_line, default -8 dB) sits over foreground dialogue.
        assert "sfx_over_foreground_dialogue" in rich
        # At least one concrete suggested patch op is emitted.
        assert (
            "move_timeline_clip(" in rich
            or "align_timeline_clip(" in rich
            or "set_timeline_clip_gain(" in rich
        )

    async def test_clean_chapter_reports_no_issues(
        self, tmp_path: Path,
    ):
        # A chapter with one quiet ambience bed and dialogue — nothing wrong.
        workspace = ProductionWorkspace.create(tmp_path, "clean")
        stems_dir = workspace.root / "stems" / "ch01"
        _tone_stem(stems_dir / "s001_l001_dialogue.wav", 600)
        write_manifest(stems_dir, Manifest(chapter_id="ch01", items=[
            ManifestItem(
                stem_label="s001_l001_dialogue", line_type="DIALOGUE",
                scene_idx=0, start_line_idx=0, end_line_idx=1,
                provider="t", voice_id="v", text="x", fingerprint="f"),
        ]))
        lib = AssetLibrary(workspace.root)
        try:
            tmp = workspace.root / "tmp_audio"
            tmp.mkdir(parents=True, exist_ok=True)
            _tone_stem(tmp / "amb.wav", 500, freq=220)
            amb = _register(lib, workspace.root, "AMBIENCE", tmp / "amb.wav")
        finally:
            lib.close()
        save_soundscape(workspace.root, Soundscape(chapter_id="ch01", scenes=[
            SoundscapeScene(scene_idx=0, ambience_layers=[
                AmbienceLayer(asset_id=amb, description="rain", gain_db=-24.0)]),
        ]))
        reg = ToolRegistry()
        register_timeline_tools(reg, workspace)
        result = await _run(reg, "review_timeline_timing", chapter_id="ch01")
        assert result.error is None
        assert "no timing issues" in result.concise


# ---------------------------------------------------------------------------
# build / render / analyze + registry contract
# ---------------------------------------------------------------------------


class TestBuildRenderAnalyze:
    async def test_build_writes_index_artifact(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(registry, "build_timeline_index", chapter_id="ch01")
        assert result.error is None, result.error
        path = ws.root / "timeline" / "ch01" / "timeline_index.json"
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["chapter_id"] == "ch01"
        assert data["sample_rate"] == _SR

    async def test_render_writes_svg_artifact(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        result = await _run(registry, "render_timeline_visual", chapter_id="ch01")
        assert result.error is None, result.error
        svg = ws.root / "timeline" / "ch01" / "timeline.svg"
        assert svg.exists()
        assert svg.read_text().startswith("<svg")

    async def test_analyze_asset_timing_by_id_and_path(
        self, ws: ProductionWorkspace, registry: ToolRegistry,
    ):
        # By workspace-relative path.
        result = await _run(
            registry, "analyze_asset_timing",
            asset_id_or_path="tmp_audio/sfx.wav", peak_band="high",
        )
        assert result.error is None, result.error
        timing = json.loads(result.rich)
        assert timing["duration_ms"] > 0
        assert timing["sample_rate"] == _SR

    async def test_analyze_rejects_traversal(self, registry: ToolRegistry):
        result = await _run(
            registry, "analyze_asset_timing",
            asset_id_or_path="../../etc/passwd",
        )
        assert result.error is not None

    def test_all_eight_tools_registered_with_flags(
        self, ws: ProductionWorkspace,
    ):
        reg = ToolRegistry()
        register_timeline_tools(reg, ws)
        for name, parallel_safe in _TIMELINE_TOOLS.items():
            assert name in reg._tools, f"{name} not registered"
            spec = reg._tools[name].spec
            assert spec.parallel_safe is parallel_safe, name
            assert spec.expensive is False, name
            assert reg._tools[name].input_model is not None
