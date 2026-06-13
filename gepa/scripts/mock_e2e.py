#!/usr/bin/env python
"""Keyless end-to-end demo of the Dramatis pipeline + Timeline Surgeon.

Runs the REAL production tools — synthesize_batch → process_stems →
import_asset → assign_ambience/music/sfx → mix_chapter → Timeline Surgeon
(build_timeline_index → review_timeline_timing → align_sfx_to_anchor →
re-mix → render_timeline_visual) — with only the *generative leaves* mocked:

  - a stub TTS provider that emits real synthetic-speech WAV bytes (no API
    key), with a speech-band energy peak near the end of each line so the
    narrator's stressed "...laughed." is locatable;
  - synthetic SFX/music/ambience assets generated locally instead of paid
    acquisition.

The headline beat: a high-pitched laugh SFX is aligned so its high-band
peak lands on the narrator's energy peak — via offset-relative-to-boundary,
never an absolute start_ms.

Usage:
    uv run python scripts/mock_e2e.py [OUTPUT_DIR]

No API keys required. Produces a real mixed WAV + timeline_index.json +
timeline.svg you can open.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from dramatis.providers.tts.base import SynthesisResult, TTSProvider, VoiceInfo
from dramatis.tools.assets import ImportAssetInput, make_import_asset
from dramatis.tools.mixing import MixChapterInput, make_mix_chapter
from dramatis.tools.processing import ProcessStemsInput, make_process_stems
from dramatis.tools.soundscape import (
    AssignAmbienceInput,
    AssignMusicInput,
    AssignSFXInput,
    make_assign_ambience,
    make_assign_music,
    make_assign_sfx,
)
from dramatis.tools.speech import SynthesizeBatchInput, make_synthesize_batch
from dramatis.tools.timeline_ops import (
    AlignSfxToAnchorInput,
    BuildTimelineIndexInput,
    RenderTimelineVisualInput,
    ReviewTimelineTimingInput,
    make_align_sfx_to_anchor,
    make_build_timeline_index,
    make_render_timeline_visual,
    make_review_timeline_timing,
)
from dramatis.workspace.manager import ProductionWorkspace

CHAPTER = "ch01"
STEM_SR = 24_000
ASSET_SR = 44_100


def banner(msg: str) -> None:
    print(f"\n\033[1;36m=== {msg} ===\033[0m")


def check(res, label: str):
    if res.error:
        print(f"\033[1;31m  ✗ {label}: {res.error}\033[0m")
        raise SystemExit(1)
    print(f"  ✓ {label}: {res.concise}")
    return res


# ---------------------------------------------------------------------------
# Synthetic audio
# ---------------------------------------------------------------------------


def _wav_bytes(mono: np.ndarray, sr: int) -> bytes:
    """Encode a mono float array to 16-bit PCM WAV bytes (stdlib only)."""
    buf = io.BytesIO()
    pcm = np.clip(mono, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _speech_signal(text: str, sr: int = STEM_SR) -> np.ndarray:
    """Voiced bed + a stress burst near the end (the 'laughed' apex)."""
    n = max(int(sr * 0.6), int(sr * len(text) * 0.06))
    t = np.arange(n) / sr
    base = 0.15 * np.sin(2 * math.pi * 180.0 * t)
    out = base.astype(np.float32)
    # Stress burst at ~75% of the line — stands in for the stressed word.
    center = int(0.75 * n)
    w = int(sr * 0.18)
    lo = max(0, center - w // 2)
    win = np.hanning(w).astype(np.float32)
    tb = np.arange(w) / sr
    burst = 0.7 * win * np.sin(2 * math.pi * 320.0 * tb)
    end = min(n, lo + w)
    out[lo:end] += burst[: end - lo].astype(np.float32)
    return out


def _hann_burst(freq: float, center_ms: int, width_ms: int, total_ms: int,
                sr: int, amp: float, floor: float = 1e-4) -> np.ndarray:
    total = int(sr * total_ms / 1000)
    out = np.full(total, floor, dtype=np.float32)
    w = int(sr * width_ms / 1000)
    start = int(sr * center_ms / 1000) - w // 2
    tb = np.arange(w) / sr
    burst = (np.hanning(w) * np.sin(2 * math.pi * freq * tb) * amp).astype(np.float32)
    lo = max(0, start)
    end = min(total, lo + w)
    out[lo:end] += burst[: end - lo]
    return out


def _write_wav_file(path: Path, mono: np.ndarray, sr: int) -> None:
    from dramatis.audio.timeline import _write_wav
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(path, mono.astype(np.float32)[np.newaxis, :], sr)


# ---------------------------------------------------------------------------
# Stub TTS provider (no API key)
# ---------------------------------------------------------------------------


class StubTTS(TTSProvider):
    @property
    def provider_name(self) -> str:
        return "mock_tts"

    async def list_voices(self, language_code: str = "en-US") -> list[VoiceInfo]:
        return [
            VoiceInfo(voice_id="Kore", name="Kore", language_code="en-US",
                      gender="FEMALE", provider="mock_tts"),
            VoiceInfo(voice_id="Puck", name="Puck", language_code="en-US",
                      gender="MALE", provider="mock_tts"),
        ]

    def estimate_cost(self, character_count: int) -> float:
        return 0.0

    async def _synthesize_impl(self, text: str, voice_id: str, **kwargs) -> SynthesisResult:
        mono = _speech_signal(text)
        return SynthesisResult(
            audio_bytes=_wav_bytes(mono, STEM_SR),
            duration_seconds=len(mono) / STEM_SR,
            character_count=len(text),
            cost=0.0,
            format="wav",
        )


# ---------------------------------------------------------------------------
# Hand-written "LLM" outputs (analysis + cast)
# ---------------------------------------------------------------------------


def write_analysis(ws: ProductionWorkspace) -> None:
    analysis_dir = ws.root / "analysis" / CHAPTER
    scenes_dir = analysis_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "characters.json").write_text(json.dumps([
        {"name": "Giant", "description": "A towering giant guarding his hall",
         "gender": "male"},
    ], indent=2), encoding="utf-8")
    scene = {
        "title": "The Giant's Hall",
        "setting_description": "A cavernous torchlit stone hall.",
        "music_mood": "tense and foreboding",
        "sound_cues": ["a booming laugh"],
        "lines": [
            {"type": "NARRATION", "character": None,
             "text": "The giant threw back his head and laughed, a high and "
                     "ringing peal that shook the rafters.",
             "acting_direction": "ominous, building"},
            {"type": "DIALOGUE", "character": "Giant",
             "text": "You dare enter my hall?",
             "acting_direction": "booming, incredulous"},
        ],
    }
    (scenes_dir / "scene_001.json").write_text(
        json.dumps(scene, indent=2), encoding="utf-8",
    )
    # No .validated marker → synthesize_batch treats this as a legacy chapter
    # and the validation gate passes (keyless).


def write_cast(ws: ProductionWorkspace) -> None:
    def entry(name: str, voice_id: str) -> dict:
        return {
            "character_name": name,
            "voice": {"provider": "mock_tts", "voice_id": voice_id,
                      "pitch": 0.0, "speed": 1.0, "accent": None,
                      "language_code": None, "temperature": None, "seed": None,
                      "volume_gain_db": 0.0, "effects_profile_id": None,
                      "custom_pronunciations": None},
            "rationale": None, "audio_profile": None, "audio_treatment": None,
        }
    cast_dir = ws.root / "cast"
    cast_dir.mkdir(parents=True, exist_ok=True)
    (cast_dir / "assignments.json").write_text(json.dumps({
        "__narrator__": entry("__narrator__", "Kore"),
        "Giant": entry("Giant", "Puck"),
    }, indent=2), encoding="utf-8")


async def import_asset(ws, rel_path: str, name: str, category: str,
                       description: str, is_loop: bool = False) -> str:
    res = await make_import_asset(ws)(ImportAssetInput(
        file_path=rel_path, name=name, category=category,
        description=description, is_loop=is_loop,
    ))
    if res.error:
        raise SystemExit(f"import_asset failed: {res.error}")
    for line in (res.rich or "").splitlines():
        if line.strip().startswith("ID:"):
            return line.split("ID:", 1)[1].strip()
    raise SystemExit(f"could not parse asset id from: {res.rich!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def run(out_root: Path) -> None:
    banner("0. Create workspace")
    ws = ProductionWorkspace.create(out_root, "mock-novel", chapter_id=CHAPTER)
    print(f"  workspace: {ws.root}")

    banner("1. Analysis + cast (mocked LLM outputs)")
    write_analysis(ws)
    write_cast(ws)
    print("  wrote analysis/ch01/scenes/scene_001.json + cast/assignments.json")

    banner("2. synthesize_batch (REAL tool, stub TTS audio)")
    res = await make_synthesize_batch(
        ws, {"mock_tts": StubTTS()}, default_provider="mock_tts",
    )(SynthesizeBatchInput(chapter_id=CHAPTER))
    check(res, "synthesize_batch")
    stems = sorted(p.name for p in (ws.root / "stems" / CHAPTER).iterdir())
    print(f"  stems: {stems}")

    banner("3. process_stems (REAL)")
    check(await make_process_stems(ws)(ProcessStemsInput(chapter_id=CHAPTER)),
          "process_stems")

    banner("4. Generate + import synthetic assets (mocked acquisition)")
    asset_dir = ws.root / "source" / CHAPTER / "_synth_assets"
    _write_wav_file(asset_dir / "laugh.wav",
                    _hann_burst(6000, 620, 140, 1500, ASSET_SR, 0.8)
                    + _hann_burst(140, 300, 240, 1500, ASSET_SR, 0.25), ASSET_SR)
    _write_wav_file(asset_dir / "music.wav",
                    _hann_burst(220, 1000, 1600, 2200, ASSET_SR, 0.3), ASSET_SR)
    _write_wav_file(asset_dir / "amb.wav",
                    _hann_burst(150, 1000, 1800, 2200, ASSET_SR, 0.2), ASSET_SR)
    def rel(n: str) -> str:
        return str((asset_dir / n).relative_to(ws.root))
    laugh_id = await import_asset(ws, rel("laugh.wav"),
                                  "high-pitched giant laugh shriek", "LAUGH",
                                  "a high, ringing, high-pitched laugh")
    music_id = await import_asset(ws, rel("music.wav"), "tense bed", "MUSIC",
                                  "low tense drone", is_loop=True)
    amb_id = await import_asset(ws, rel("amb.wav"), "hall room tone", "AMBIENCE",
                                "echoing stone hall", is_loop=True)
    print(f"  laugh={laugh_id[:8]}  music={music_id[:8]}  amb={amb_id[:8]}")

    banner("5. Build soundscape (REAL tools)")
    check(await make_assign_ambience(ws)(AssignAmbienceInput(
        chapter_id=CHAPTER, scene_idx=0, description="echoing stone hall",
        asset_id=amb_id, gain_db=-18.0)), "assign_ambience")
    check(await make_assign_music(ws)(AssignMusicInput(
        chapter_id=CHAPTER, scene_idx=0, description="tense bed", asset_id=music_id,
        role="bed", gain_db=-22.0)), "assign_music")
    # The laugh SFX, anchored to the narrator line, deliberately offset 0 so it
    # starts at the line boundary (NOT on the stressed 'laughed' yet).
    check(await make_assign_sfx(ws)(AssignSFXInput(
        chapter_id=CHAPTER, scene_idx=0,
        description="high-pitched laugh as the giant laughs",
        trigger="before_line", anchor_line_idx=0, anchor_line_type="NARRATION",
        asset_id=laugh_id, offset_ms=0, gain_db=-7.0, fade_out_ms=400)),
        "assign_sfx")

    banner("6. mix_chapter (REAL — enhanced soundscape render)")
    res = await make_mix_chapter(ws)(MixChapterInput(chapter_id=CHAPTER))
    check(res, "mix_chapter (before surgery)")

    # ---- Timeline Surgeon ----
    banner("7. Timeline Surgeon: build_timeline_index")
    res = check(await make_build_timeline_index(ws)(
        BuildTimelineIndexInput(chapter_id=CHAPTER)), "build_timeline_index")
    index = json.loads((ws.root / "timeline" / CHAPTER / "timeline_index.json").read_text())
    print("  items:", [it["item_id"] for it in index["items"]])
    target = next((a for a in index["anchors"]
                   if a["anchor_id"] == "line_energy_peak:s001_l001_narration"), None)
    sfx = next(it for it in index["items"] if it["item_id"] == "sfx:0:0")
    print(f"  narrator energy peak = {target['time_ms'] if target else '?'} ms "
          f"(confidence {target.get('confidence') if target else '?'})")
    print(f"  laugh BEFORE: boundary={sfx['boundary_abs_ms']} offset={sfx['offset_ms']} "
          f"derived_start={sfx['derived_start_ms']} asset_peak={sfx['asset_peak_ms']}"
          f"({sfx['asset_peak_kind']}) derived_peak={sfx['derived_peak_ms']}")

    banner("8. Timeline Surgeon: review_timeline_timing")
    res = check(await make_review_timeline_timing(ws)(
        ReviewTimelineTimingInput(chapter_id=CHAPTER)), "review_timeline_timing")
    report = json.loads(res.rich)
    for issue in report["issues"]:
        print(f"    [{issue['severity']}] {issue['kind']} {issue['item_id']}: "
              f"{issue['description']}")

    banner("9. Timeline Surgeon: align laugh peak → narrator's 'laughed'")
    res = check(await make_align_sfx_to_anchor(ws)(AlignSfxToAnchorInput(
        chapter_id=CHAPTER, sfx_id="sfx:0:0",
        target_anchor_id="line_energy_peak:s001_l001_narration",
        peak_kind="preferred")), "align_sfx_to_anchor")
    p = json.loads(res.rich)
    print(f"  offset {p['old_offset_ms']} → {p['new_offset_ms']} ms "
          f"(Δ{p['delta_ms']:+d}); peak_kind={p['chosen_peak_kind']}")
    print(f"  expected peak {p['expected_new_peak_ms']} ms  vs  target "
          f"{p['target_anchor_abs_ms']} ms  → Δ "
          f"{p['expected_new_peak_ms'] - p['target_anchor_abs_ms']:+d} ms")
    ss = (ws.root / "soundscape" / CHAPTER / "soundscape.json").read_text()
    print(f"  canonical soundscape contains 'start_ms'? "
          f"{'YES (BUG)' if 'start_ms' in ss else 'no ✓'}")

    banner("10. Re-mix + render visual")
    check(await make_mix_chapter(ws)(MixChapterInput(chapter_id=CHAPTER)),
          "mix_chapter (after surgery)")
    check(await make_render_timeline_visual(ws)(
        RenderTimelineVisualInput(chapter_id=CHAPTER)), "render_timeline_visual")

    banner("DONE — open these")
    print(f"  mix:   {ws.root / 'mix' / CHAPTER / f'{CHAPTER}_mix.wav'}")
    print(f"  index: {ws.root / 'timeline' / CHAPTER / 'timeline_index.json'}")
    print(f"  svg:   {ws.root / 'timeline' / CHAPTER / 'timeline.svg'}")


def main() -> None:
    out_root = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else Path(tempfile.mkdtemp(prefix="dramatis_mock_e2e_"))
    )
    out_root.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(out_root))


if __name__ == "__main__":
    main()
