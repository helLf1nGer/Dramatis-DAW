"""Offline demo of the Timeline Surgeon — no web app, no paid APIs.

Seeds a tiny synthetic chapter (syllabic dialogue stems + a SFX asset with a
clear peak + a soundscape), then walks the surgeon's flow:

    build_timeline_index → render_timeline_visual → review_timeline_timing

and prints the suggested patch ops. With ``--apply`` it performs the safe
deterministic auto-patches — including at least one **SFX peak → energy_peak
anchor** alignment end to end — and re-renders the index + visual.

Usage:
    python scripts/demo_timeline_surgeon.py            # inspect only
    python scripts/demo_timeline_surgeon.py --apply    # apply safe patches
    python scripts/demo_timeline_surgeon.py --apply --keep   # keep the temp ws
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

# Prefer this checkout's source over any editable install (so the demo runs
# from a git worktree whose dramatis/ differs from the installed package).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from dramatis.assets.library import (  # noqa: E402
    AssetLibrary,
    AssetMetadata,
    generate_asset_id,
)
from dramatis.audio.inventory import (  # noqa: E402
    Manifest,
    ManifestItem,
    write_manifest,
)
from dramatis.audio.soundscape import (  # noqa: E402
    AmbienceLayer,
    SFXAnchor,
    SFXEntry,
    Soundscape,
    SoundscapeScene,
    save_soundscape,
)
from dramatis.audio.timeline import _write_wav  # noqa: E402
from dramatis.audio.timeline_index import build_timeline_index  # noqa: E402
from dramatis.core.models import ToolCallRequest  # noqa: E402
from dramatis.runtime.registry import ToolRegistry  # noqa: E402
from dramatis.tools.timeline_ops import register_timeline_tools  # noqa: E402
from dramatis.workspace.manager import ProductionWorkspace  # noqa: E402

_SR = 32_000


def _syllabic_stem(path: Path, duration_ms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(_SR * duration_ms / 1000)
    t = np.arange(n) / _SR
    sig = np.zeros(n, dtype=np.float32)
    for center in (0.2, 0.45, 0.7):
        env = np.exp(-0.5 * ((t - center * duration_ms / 1000.0 / 0.7) / 0.035) ** 2)
        sig += (0.5 * env * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    _write_wav(path, sig, _SR)


def _peak_asset(path: Path, peak_ms: int, total_ms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(_SR * total_ms / 1000)
    t = np.arange(n) / _SR
    env = np.exp(-0.5 * ((t - peak_ms / 1000.0) / 0.03) ** 2)
    sig = (0.85 * env * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
    _write_wav(path, sig, _SR)


def _seed(ws: ProductionWorkspace) -> None:
    stems = ws.root / "stems" / "ch01"
    _syllabic_stem(stems / "s001_l001_narration.wav", 1000)
    _syllabic_stem(stems / "s001_l002_dialogue.wav", 900)
    write_manifest(stems, Manifest(chapter_id="ch01", items=[
        ManifestItem(stem_label="s001_l001_narration", line_type="NARRATION",
                     scene_idx=0, start_line_idx=0, end_line_idx=1, provider="t",
                     voice_id="v1", text="She turned and laughed.", fingerprint="f1"),
        ManifestItem(stem_label="s001_l002_dialogue", line_type="DIALOGUE",
                     character="Alice", scene_idx=0, start_line_idx=1,
                     end_line_idx=2, provider="t", voice_id="v2",
                     text="You always say that.", fingerprint="f2"),
    ]))

    tmp = ws.root / "tmp_audio"
    _peak_asset(tmp / "laugh.wav", peak_ms=300, total_ms=600)
    lib = AssetLibrary(ws.root)
    try:
        meta = AssetMetadata(id=generate_asset_id(), category="SFX", name="laugh",
                             source="user", license="CC0", file_path="")
        lib.add(meta, audio_path=tmp / "laugh.wav")
        laugh_id = meta.id
        amb = AssetMetadata(id=generate_asset_id(), category="AMBIENCE",
                            name="room", source="user", license="CC0", file_path="")
        _peak_asset(tmp / "room.wav", peak_ms=100, total_ms=400)
        lib.add(amb, audio_path=tmp / "room.wav")
        amb_id = amb.id
    finally:
        lib.close()

    # A laugh placed at the FIRST word of the narration line (offset 0) — its
    # apex lands on "She", not the stressed "laughed". The surgeon will align
    # its peak to the line's energy_peak.
    save_soundscape(ws.root, Soundscape(chapter_id="ch01", scenes=[
        SoundscapeScene(
            scene_idx=0, title="The Parlor",
            ambience_layers=[AmbienceLayer(asset_id=amb_id, description="room tone")],
            sfx=[SFXEntry(
                asset_id=laugh_id, description="a bright laugh",
                trigger="before_line",
                anchor=SFXAnchor(scene_idx=0, line_idx=0, line_type="NARRATION"),
                resolved_stem="s001_l001_narration",
                gain_db=-6.0,
            )],
        ),
    ]))


async def _run(reg: ToolRegistry, name: str, **arguments):
    res = await reg.execute(ToolCallRequest(id="demo", name=name, arguments=arguments))
    tag = "ERROR" if res.error else "ok"
    print(f"\n[{name}] {tag}")
    print(f"  {res.error or res.concise}")
    if res.rich and not res.error:
        for line in res.rich.splitlines():
            print(f"    {line}")
    return res


async def main() -> None:
    ap = argparse.ArgumentParser(description="Timeline Surgeon offline demo")
    ap.add_argument("--apply", action="store_true",
                    help="apply the safe deterministic auto-patches")
    ap.add_argument("--keep", action="store_true",
                    help="keep the temp workspace instead of deleting it")
    args = ap.parse_args()

    ws_root = Path(tempfile.mkdtemp(prefix="dramatis_timeline_demo_"))
    try:
        ws = ProductionWorkspace.create(ws_root, "demo-novel")
        _seed(ws)
        reg = ToolRegistry()
        register_timeline_tools(reg, ws)

        print(f"Workspace: {ws_root}")
        await _run(reg, "build_timeline_index", chapter_id="ch01")
        await _run(reg, "render_timeline_visual", chapter_id="ch01")
        await _run(reg, "review_timeline_timing", chapter_id="ch01")

        if args.apply:
            # Demonstrate the headline op: align the laugh's PEAK to the
            # narration line's energy_peak (its stressed syllable).
            index = build_timeline_index(ws, "ch01")
            sfx = next((e for e in index.soundscape if e.kind == "sfx"), None)
            ep = next((a for a in index.anchors if a.kind == "energy_peak"), None)
            if sfx and ep:
                print(f"\n>>> aligning {sfx.clip_id} peak → {ep.anchor_id}")
                await _run(reg, "align_timeline_clip", chapter_id="ch01",
                           clip_id=sfx.clip_id, anchor_id=ep.anchor_id,
                           alignment="asset_peak_to_anchor", peak_band="high")
                # The peak now lands on the stressed syllable, but the laugh is
                # still loud over the line — pull its level down too.
                print(f"\n>>> easing {sfx.clip_id} under the dialogue")
                await _run(reg, "set_timeline_clip_gain", chapter_id="ch01",
                           clip_id=sfx.clip_id, gain_db=-18.0)
            else:
                print("\n(no SFX + energy_peak pair found to align)")

            print("\n>>> re-verifying after patches")
            await _run(reg, "review_timeline_timing", chapter_id="ch01")

        art = ws.root / "timeline" / "ch01"
        print(f"\nArtifacts:\n  {art / 'timeline_index.json'}\n  {art / 'timeline.svg'}")
        if args.keep:
            print(f"\nKept workspace at {ws_root}")
    finally:
        if not args.keep:
            shutil.rmtree(ws_root, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
