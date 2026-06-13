"""Synthetic 'mistimed soundscape' scenarios for GEPA optimization.

Each scenario is a real, keyless Dramatis workspace (synthetic stems with a
speech-band energy peak + synthetic SFX/music/ambience assets) carrying a
deliberately *broken* soundscape — a laugh that starts on the line boundary
instead of the stressed word, a too-loud music bed, an SFX whose derived
start is negative. The Timeline Surgeon policy must propose patches that fix
them. No API keys, no full pipeline — the soundscape is written directly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dramatis.assets.library import AssetLibrary, AssetMetadata
from dramatis.audio.soundscape import (
    AmbienceLayer,
    MusicLayer,
    SFXAnchor,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
    save_soundscape,
)
from dramatis.audio.timeline import _write_wav
from dramatis.workspace.manager import ProductionWorkspace

CHAPTER = "ch01"
_STEM_SR = 24_000
_ASSET_SR = 44_100


# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------


def _speech(text_len: int, peak_frac: float = 0.75) -> np.ndarray:
    n = max(int(_STEM_SR * 0.6), int(_STEM_SR * text_len * 0.06))
    t = np.arange(n) / _STEM_SR
    out = (0.15 * np.sin(2 * math.pi * 180.0 * t)).astype(np.float32)
    w = int(_STEM_SR * 0.18)
    c = int(peak_frac * n)
    lo = max(0, c - w // 2)
    tb = np.arange(w) / _STEM_SR
    burst = (0.7 * np.hanning(w) * np.sin(2 * math.pi * 320.0 * tb)).astype(np.float32)
    end = min(n, lo + w)
    out[lo:end] += burst[: end - lo]
    return out


def _hann_burst(freq, center_ms, width_ms, total_ms, amp, floor=1e-4) -> np.ndarray:
    total = int(_ASSET_SR * total_ms / 1000)
    out = np.full(total, floor, dtype=np.float32)
    w = int(_ASSET_SR * width_ms / 1000)
    start = int(_ASSET_SR * center_ms / 1000) - w // 2
    tb = np.arange(w) / _ASSET_SR
    burst = (np.hanning(w) * np.sin(2 * math.pi * freq * tb) * amp).astype(np.float32)
    lo = max(0, start)
    end = min(total, lo + w)
    out[lo:end] += burst[: end - lo]
    return out


def _write_stem(stems_dir: Path, label: str, mono: np.ndarray) -> None:
    stems_dir.mkdir(parents=True, exist_ok=True)
    _write_wav(stems_dir / f"{label}.wav", mono[np.newaxis, :], _STEM_SR)
    (stems_dir / f"{label}.meta").write_text("fp", encoding="utf-8")


def _add_asset(lib: AssetLibrary, ws_root: Path, asset_id, category, name, mono) -> None:
    path = ws_root / "tmp_audio" / f"{asset_id}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(path, mono[np.newaxis, :], _ASSET_SR)
    lib.add(
        AssetMetadata(id=asset_id, category=category, name=name,
                      source="user", license="CC0", file_path=""),
        audio_path=path,
    )


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    scenario_id: str
    description: str
    ws_root: Path
    initial_soundscape: dict  # serialized Soundscape (canonical reset state)
    target_sfx_id: str | None = None      # headline SFX to land on an anchor
    target_anchor_id: str | None = None   # the line_energy_peak it should hit
    # filled in after the initial index is built:
    baseline_severity: int = 0
    baseline_peak_dist_ms: int | None = None
    issues_json: str = ""
    items_json: str = ""
    meta: dict = field(default_factory=dict)


def _build_base_workspace(root: Path, name: str) -> ProductionWorkspace:
    ws = ProductionWorkspace.create(root, name, chapter_id=CHAPTER)
    stems = ws.root / "stems" / CHAPTER
    # Narrator line "the giant laughed" — stress burst near the end.
    _write_stem(stems, "s001_l001_narration", _speech(text_len=70, peak_frac=0.75))
    # A following dialogue line (so tail-bleed scenarios have a 'next line').
    _write_stem(stems, "s001_l002_dialogue", _speech(text_len=24, peak_frac=0.4))
    lib = AssetLibrary(ws.root)
    try:
        _add_asset(lib, ws.root, "a-laugh", "LAUGH", "high pitched giant laugh shriek",
                   _hann_burst(6000, 620, 140, 1500, 0.8)
                   + _hann_burst(140, 300, 240, 1500, 0.25))
        _add_asset(lib, ws.root, "a-music", "MUSIC", "tense bed",
                   _hann_burst(220, 1000, 1600, 2200, 0.3))
        _add_asset(lib, ws.root, "a-amb", "AMBIENCE", "room tone",
                   _hann_burst(150, 1000, 1800, 2200, 0.2))
        _add_asset(lib, ws.root, "a-longtail", "IMPACT", "boom with long ringing tail",
                   _hann_burst(90, 120, 200, 2600, 0.9)
                   + _hann_burst(90, 1600, 1600, 2600, 0.5))
    finally:
        lib.close()
    return ws


def _laugh_sfx(offset_ms: int, asset="a-laugh", gain=-7.0, fade=400) -> SFXEntry:
    return SFXEntry(
        asset_id=asset,
        description="high-pitched laugh as the giant laughs",
        trigger="before_line",
        anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="NARRATION"),
        resolved_stem="s001_l001_narration",
        offset_ms=offset_ms, gain_db=gain, fade_out_ms=fade,
    )


def _scene(sfx=None, music=None, ambience=None) -> SoundscapeScene:
    return SoundscapeScene(
        scene_idx=0,
        sfx=list(sfx or []),
        music_cues=list(music or []),
        ambience_layers=list(ambience or []),
    )


def _soundscape(scene: SoundscapeScene) -> Soundscape:
    return Soundscape(chapter_id=CHAPTER, scenes=[scene])


# Each builder returns (Soundscape, target_sfx_id, target_anchor_id, description)
def _spec_laugh_unaligned():
    sc = _soundscape(_scene(sfx=[_laugh_sfx(offset_ms=0)]))
    return (sc, "sfx:0:0", "line_energy_peak:s001_l001_narration",
            "Laugh SFX starts at the line boundary (offset 0) instead of on the "
            "narrator's stressed laugh; align its high-band peak to the energy peak.")


def _spec_loud_bed():
    sc = _soundscape(_scene(
        sfx=[_laugh_sfx(offset_ms=0)],
        music=[MusicLayer(asset_id="a-music", description="tense bed", role="bed",
                          gain_db=-3.0)],
    ))
    return (sc, "sfx:0:0", "line_energy_peak:s001_l001_narration",
            "Music bed is far too loud for an under-dialogue bed (-3 dB); turn it "
            "down. The laugh is also unaligned.")


def _spec_loud_ambience():
    sc = _soundscape(_scene(
        ambience=[AmbienceLayer(asset_id="a-amb", description="room tone",
                                gain_db=-6.0)],
    ))
    return (sc, None, None,
            "Ambience bed gain (-6 dB) is too loud; reduce it.")


def _spec_negative_start():
    sc = _soundscape(_scene(sfx=[_laugh_sfx(offset_ms=-4000)]))
    return (sc, "sfx:0:0", "line_energy_peak:s001_l001_narration",
            "Laugh SFX has a large negative offset, putting its derived start "
            "before the chapter; bring it back, ideally aligned to the energy peak.")


def _spec_tail_bleed():
    sc = _soundscape(_scene(
        sfx=[SFXEntry(asset_id="a-longtail", description="booming impact",
                      trigger="before_line",
                      anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="NARRATION"),
                      resolved_stem="s001_l001_narration",
                      offset_ms=0, gain_db=-8.0, fade_out_ms=0)],
    ))
    return (sc, None, None,
            "A long-tailed impact SFX rings past the start of the next line; add a "
            "fade-out so its tail no longer bleeds over the dialogue.")


_SPECS = {
    "laugh_unaligned": _spec_laugh_unaligned,
    "loud_bed": _spec_loud_bed,
    "loud_ambience": _spec_loud_ambience,
    "negative_start": _spec_negative_start,
    "tail_bleed": _spec_tail_bleed,
}


def build_scenarios(root: Path, names: list[str] | None = None) -> list[Scenario]:
    """Materialize one workspace per scenario under ``root``."""
    from optim.evaluate import compute_scenario_baseline  # local import (cycle-free)

    names = names or [
        "laugh_unaligned", "loud_bed", "loud_ambience", "negative_start",
    ]
    scenarios: list[Scenario] = []
    for i, name in enumerate(names):
        sc, sfx_id, anchor_id, desc = _SPECS[name]()
        ws = _build_base_workspace(root, f"scn-{i:02d}-{name}")
        save_soundscape(ws.root, sc)
        scenario = Scenario(
            scenario_id=name,
            description=desc,
            ws_root=ws.root,
            initial_soundscape=json.loads(sc.model_dump_json()),
            target_sfx_id=sfx_id,
            target_anchor_id=anchor_id,
        )
        compute_scenario_baseline(scenario)  # fills issues_json/items_json/baselines
        scenarios.append(scenario)
    return scenarios
