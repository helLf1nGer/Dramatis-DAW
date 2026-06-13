# Timeline Surgeon

An agent-facing DAW control surface for narrative audio. It builds a precise
per-chapter timeline index, inspects SFX/music/ambience placement, renders a
DAW-like SVG, and applies **small, deterministic, reversible** timeline patches
(align, move, trim, gain) — without redesigning the soundscape.

It exists because the Sound Designer's placement is often conceptually right
but the *timing* is off: a laugh lands on the first word instead of the
stressed one, an effect buries a line, a tail bleeds across the next line, a
thud overhangs into silence. The Surgeon fixes the numbers.

## Modules

| Module | Role |
|--------|------|
| `dramatis/audio/asset_timing.py` | Per-asset timing fingerprint (duration, broadband + high-band peak, attack, tail, rms). |
| `dramatis/audio/timeline_index.py` | Derived, read-only chapter read-model (dialogue, scenes, soundscape placements, anchors, regions). |
| `dramatis/audio/timeline_visual.py` | Dependency-light DAW-like SVG of the index. |
| `dramatis/tools/timeline_ops.py` | The 8 native typed tools + `resolve_timeline_id`. |
| `dramatis/agents/builtin/timeline_surgeon.md` | The dispatchable sub-agent. |
| `scripts/demo_timeline_surgeon.py` | Offline, no-API end-to-end demo. |

## The data-model wall (read this before changing anything)

There is **no "clip" entity and no per-entry absolute `start_ms`** in durable
state. SFX / music / ambience are stored as `SoundscapeScene` sub-lists
addressed by list index; positions are *derived at render time*:

- **SFX** (`SFXEntry`) carry exactly one positional knob: **`offset_ms`**,
  relative to a trigger boundary (`before_line` / `after_line` /
  `at_scene_start` / `at_scene_end`). Also `gain_db` and `fade_out_ms`. There is
  **no** `fade_in_ms` / `duration_ms` / `pan` / `source_offset` / `start_ms`.
- **Music** (`MusicLayer`) position is derived 100% from `role` + scene
  boundaries (+ preroll + bed crossfade). It has **no** positional field — it
  **cannot** be aligned or moved. It does carry `duration_ms`, fades, `gain_db`.
- **Ambience** (`AmbienceLayer`) is a continuous bed spanning the scene — no
  start, only fades + `gain_db`.
- **Dialogue** lines are sequential stem concatenation — not soundscape entries
  and not patchable.

`soundscape.json` is the **source of truth**. `timeline/{chapter_id}/timeline_index.json`
is a **derived read-model** — never authoritative. The only durable mutations
land in `soundscape.json` (`offset_ms` / `gain_db` / fades / `duration_ms`),
after which the index + SVG are rebuilt.

### Synthetic ids + the resolver

Ids are minted as **`kind:scene_idx:index`** where `kind ∈ {sfx, music,
ambience, dialogue}`, `scene_idx` is the 0-indexed `SoundscapeScene.scene_idx`,
and `index` is the position in that scene's *resolved* list (matching
`resolved_*_cues()` ordering). Examples: `sfx:0:1`, `music:2:0`, `ambience:1:0`.

`resolve_timeline_id(soundscape, clip_id)` parses the id and returns the **live
entry object** on the scene list (`scene.sfx[i]` / `scene.music_cues[i]` /
`scene.ambience_layers[i]`) — not a `resolved_*()` copy — so mutating it and
saving reaches what the renderer reads. For **legacy-only** scenes (singular
`music`/`ambience` set, list empty) it **lifts** the legacy value into the list
field first. Dialogue ids and malformed/out-of-range ids return a structured
error.

### Live-list mutation rule

`resolved_ambience_layers()` / `resolved_music_cues()` return `list(...)`
**copies**, and the legacy fallback returns a fresh `[self.ambience]` /
`[self.music]`. Mutating those does **not** write back. Patch tools mutate the
live `SoundscapeScene` list element directly (via `resolve_timeline_id`).

## Per-kind, field-aware tool matrix

| op | sfx | music | ambience | dialogue |
|----|-----|-------|----------|----------|
| **set_gain** | ✅ `gain_db` | ✅ `gain_db` | ✅ `gain_db` | ❌ reject |
| **align** (peak→anchor) | ✅ `offset_ms` | ❌ reject (role-derived) | ❌ reject (continuous bed) | ❌ reject |
| **move** (`delta_ms`) | ✅ `offset_ms`, clamped | ❌ reject | ❌ reject | ❌ reject |
| **trim** | `fade_out_ms` only (start-trim rejected) | `duration_ms` (one-shot roles only) + `fade_in_ms`/`fade_out_ms` | `fade_in_ms`/`fade_out_ms` | ❌ reject |

`set_gain` validates `-48.0 ≤ gain_db ≤ +6.0`. Every rejection returns
`ToolCallResult(error=...)` with the kind and reason — never a silent no-op,
never a raise. A music **bed**'s duration is derived (scene span + preroll), so
a duration-trim on a bed is rejected — only one-shot roles
(intro/rise/sting/button) honor `duration_ms`. A pure fade edit on a
natural-length cue (`duration_ms == 0`) preserves that sentinel.

## The align formula

There is no absolute start to persist — only `offset_ms`. The renderer computes
`start_abs = boundary_abs(trigger, anchor, parent_scene_idx) + offset_ms`. To
land the asset's start/peak/end on a target anchor we **solve for the offset**:

```
boundary_abs_ms = _resolve_sfx_position(entry, …, parent_scene_idx) - entry.offset_ms
asset_ref_ms    = { asset_start_to_anchor: 0,
                    asset_peak_to_anchor:  asset_timing.peak_ms (broadband or high),
                    asset_end_to_anchor:   asset_timing.duration_ms }[alignment]
new_offset_ms   = target_anchor_abs_ms - asset_ref_ms - boundary_abs_ms + offset_ms(nudge)
```

The boundary is resolved by reusing the renderer's own `_resolve_sfx_position`,
threading `parent_scene_idx = scene.scene_idx` exactly as it does — a default of
0 mis-places SFX for any scene N>0 (a verified bug class). If the resolved start
would be `< 0` the offset is clamped so the start is `0`, with a warning.

## Anchors and the `energy_peak`

The index emits anchors for chapter/scene/line start+end, `clip_start`,
`clip_peak`, `soundscape_event`, and a **line-level `energy_peak`** — the
narrator's stressed-syllable instant. The `energy_peak` is computed by reusing
`voice_analysis`'s `scipy.signal.find_peaks` call on the **broadband per-frame
RMS-dBFS envelope** (same `distance`/`prominence`), with a fresh frame→ms
conversion (`hop_len = round(sr * _HOP_MS / 1000)`). No peak found → the anchor
is omitted with a warning.

### No word-level alignment

There is **no word-level timing** anywhere in this pipeline — no TTS provider
returns word timestamps, there are no `.timings.json` sidecars. A `word:scene:line`
anchor is accepted only as a graceful-degradation tier: it silently maps to
`energy_peak:scene:line` **with a visible warning**. No tool, prompt, or doc
claims word-level alignment.

## Band-limited peak + the Nyquist clamp

`asset_timing` reports a broadband `peak_ms` and a band-limited `high_peak_ms`
(a high-pass apex for high-pitched events). The high-band corner is clamped
against **each asset's actual decoded sample rate** (`sr/2 - 1`), implemented as
a high-pass (never a band whose upper edge ≥ Nyquist), and falls back to the
broadband peak with a warning on clips too short to filter. Audio is always
loaded through the shared `dramatis.audio.timeline._load_clip_audio` (pedalboard
for WAV, pydub for MP3); the index reads the actual stem sample rate, never a
hardcoded 24 kHz.

## Tools (all `expensive=False`)

| tool | parallel_safe | notes |
|------|---------------|-------|
| `build_timeline_index` | ✅ | writes `timeline_index.json` (atomic) |
| `analyze_asset_timing` | ✅ | library id or sandboxed path; `peak_band` |
| `render_timeline_visual` | ❌ | writes `timeline.svg` (atomic) |
| `align_timeline_clip` | ❌ | SFX only; solves for `offset_ms` |
| `move_timeline_clip` | ❌ | SFX only; clamps resolved start ≥ 0 |
| `trim_timeline_clip` | ❌ | field-aware per matrix |
| `set_timeline_clip_gain` | ❌ | sfx/music/ambience; rejects dialogue |
| `review_timeline_timing` | ✅ | deterministic verify primitive |

`review_timeline_timing` is the surgeon's verify primitive: it flags loud SFX
over foreground dialogue, audio dangling past the last dialogue line, dense
overlaps, and music tails crossing a line start, and returns concrete suggested
tool calls. The re-render-to-verify path is the existing `mix_chapter`
(`expensive=False`, no cost confirmation); the expensive `review_chapter_mix`
is intentionally **not** in the surgeon's core loop.

## Demo

```bash
python scripts/demo_timeline_surgeon.py          # build → render → review (inspect)
python scripts/demo_timeline_surgeon.py --apply  # + align a laugh's peak to the
                                                 #   energy_peak, ease its gain, re-verify
```

The demo seeds a synthetic chapter in a temp workspace (no APIs) and prints the
artifact paths.

## Divergences from the original spec (live code won)

The build-day spec referenced a few things that do not exist in this tree; the
kickoff rule is "follow the live code and record the divergence here":

1. **`dramatis/core/fs.py` / `atomic_write_text(path, data, *, durable=False)`
   do not exist.** The repo's convention is an inline temp-file + `os.replace`
   (see `save_soundscape`, `write_manifest`). `timeline_ops.py` uses a local
   `_atomic_write_text` following that pattern; `timeline_index.py` itself
   writes nothing.
2. **`ProductionWorkspace._CHAPTER_SCOPED_DIRS` is a tuple**, and there is no
   public `chapter_dir()` helper — chapter paths are built as
   `ws.root / subdir / chapter_id`. `"timeline"` was appended to the tuple so
   `create()`/`add_chapter()` scaffold `timeline/{chapter_id}/`.
3. **"clip resolved beyond chapter end"** is interpreted as *audio dangling past
   the last dialogue line* (`max(line.end_ms)`). The index's total `duration_ms`
   is itself the max clip end, so comparing against it is a no-op; music tails
   are exempt (closing tails are intentional).
4. **`include_energy_peaks` is a separate flag** from `include_asset_timing`
   (default on). `energy_peak` is a core line anchor the align tool targets, so
   it must not vanish when per-asset timing is disabled.
5. **Latent bug left untouched (out of scope):** `voice_analysis.py:112`
   (`_to_mono`-style channel mix) uses the same shape heuristic that was a real
   defect in `asset_timing._to_mono` (now fixed to always mix over axis 0). It
   is masked in `voice_analysis` by that module's forced 24 kHz resample. Flagged
   for the maintainers rather than changed here.
