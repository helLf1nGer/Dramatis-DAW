"""Asset waveform timing analysis for Timeline Surgeon.

Computes the per-asset timing landmarks needed to land an asset's
*peak* on a target anchor without guessing timestamps:

- ``broad_peak_ms``     — time of maximum absolute amplitude (full band).
- ``high_band_peak_ms`` — time of the high-band energy peak (laughs,
  shrieks, sparkles read here, not on the broad peak). Optional: ``None``
  when the sample rate has no usable high band or the DSP fails.
- ``attack_ms`` / ``tail_ms`` — onset and audible-end landmarks.
- ``rms_db``            — full-file loudness.
- ``preferred_peak_ms`` / ``preferred_peak_kind`` — which peak to align,
  chosen from the asset's category (high-pitched → high band; impact →
  broad; unknown → broad with a warning).

Decoding reuses the shared timeline loader (``_load_clip_audio``: WAV via
pedalboard, MP3 via pydub) so anything ``mix_chapter`` can decode, this
can decode too. No new dependencies — only numpy + scipy, already used
across the audio package.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, Field

from dramatis.audio.timeline import _compute_rms_envelope, _load_clip_audio

if TYPE_CHECKING:
    from dramatis.assets.library import AssetMetadata

logger = logging.getLogger(__name__)

PeakKind = Literal["high_band", "broad_abs"]

# Lowest frequency considered "high band". A laugh/shriek/sparkle puts
# its salient brightness above this; a thump/boom does not.
_HIGH_BAND_HZ = 2000.0
# Silence floor (matches the mixer's -40 dBFS convention).
_SILENCE_FLOOR = 10 ** (-40.0 / 20.0)
# Onset threshold as a fraction of the broad peak amplitude.
_ATTACK_FRAC = 0.2
# RMS window for peak-envelope detection.
_ENV_WINDOW_MS = 15.0

# Category signals. Matched against category_hint + asset metadata.
_HIGH_KEYWORDS = (
    "laugh", "laughter", "giggle", "chuckle", "cackle", "shriek", "scream",
    "screech", "squeal", "sparkle", "shimmer", "chime", "bell", "glass",
    "whistle", "twinkle", "sizzle", "hiss", "chirp", "high", "high_pitched",
    "high-pitched", "highpitched", "ring", "ringing", "tinkle",
)
_IMPACT_KEYWORDS = (
    "boom", "impact", "slam", "explosion", "explode", "blast", "thud",
    "thump", "crash", "smash", "punch", "hit", "kick", "drum", "bass",
    "rumble", "door", "stomp", "footstep", "collision", "knock", "low",
    "whoosh", "rumbling",
)


class AssetTiming(BaseModel):
    """Timing landmarks for a single audio asset (all times ms from start)."""

    duration_ms: int = Field(description="Total asset duration in ms.")
    sample_rate: int = Field(description="Decoded sample rate (Hz).")
    channels: int = Field(description="Channel count.")
    broad_peak_ms: int = Field(
        description="Time of maximum absolute amplitude over the full band.",
    )
    high_band_peak_ms: int | None = Field(
        default=None,
        description=(
            "Time of the high-band (>2 kHz) energy peak, or null when no "
            "usable high band exists (sample rate too low) or DSP failed."
        ),
    )
    attack_ms: int = Field(
        description="First time the signal exceeds 20% of the broad peak.",
    )
    tail_ms: int = Field(
        description=(
            "Time of the last sample above the silence floor — where "
            "audible content effectively ends."
        ),
    )
    rms_db: float = Field(description="Full-file RMS level (dBFS).")
    preferred_peak_ms: int = Field(
        description="Peak to align on, chosen by category.",
    )
    preferred_peak_kind: PeakKind = Field(
        description="Which peak preferred_peak_ms refers to.",
    )
    warnings: list[str] = Field(default_factory=list)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Collapse a (channels, samples) buffer to mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return arr.mean(axis=0).astype(np.float32, copy=False)


def _samples_to_ms(sample: int, sr: int) -> int:
    return int(round(sample * 1000.0 / sr)) if sr > 0 else 0


def _high_band_peak_ms(
    mono: np.ndarray, sr: int, warnings: list[str],
) -> int | None:
    """Peak time of the >2 kHz band, or None if not computable."""
    nyquist = sr / 2.0
    if nyquist <= _HIGH_BAND_HZ:
        warnings.append(
            f"high_band_peak unavailable: sample rate {sr} Hz has no usable "
            f"band above {int(_HIGH_BAND_HZ)} Hz",
        )
        return None
    if mono.size < 64:
        warnings.append("high_band_peak unavailable: asset too short")
        return None
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            4, _HIGH_BAND_HZ, btype="highpass", fs=sr, output="sos",
        )
        filtered = sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)
    except Exception as exc:  # pragma: no cover - defensive
        warnings.append(f"high_band_peak unavailable: DSP error ({exc})")
        return None

    window = max(1, int(sr * _ENV_WINDOW_MS / 1000.0))
    envelope = _compute_rms_envelope(filtered, window)
    if envelope.size == 0 or float(np.max(envelope)) <= 0.0:
        return None
    return _samples_to_ms(int(np.argmax(envelope)), sr)


def _word_match(haystack: str, keywords: tuple[str, ...]) -> bool:
    """True if any keyword appears at a word boundary in ``haystack``.

    Word-boundary (prefix) matching, not naive substring: ``thigh`` must
    not match ``high`` and ``during`` must not match ``ring``, while
    ``laughing`` still matches ``laugh``.
    """
    return any(re.search(r"\b" + re.escape(kw), haystack) for kw in keywords)


def _classify_peak_preference(
    category_hint: str | None,
    asset_meta: "AssetMetadata | None",
) -> PeakKind | None:
    """Decide which peak to prefer from category signals.

    Returns ``"high_band"`` for high-pitched assets, ``"broad_abs"`` for
    impacts, and ``None`` when the category gives no clear signal. Impacts
    are checked FIRST so a compound like "high-impact collision" routes to
    the broad peak (the explicit impact word wins) rather than matching the
    "high" in "high-impact".
    """
    parts: list[str] = []
    if category_hint:
        parts.append(category_hint)
    if asset_meta is not None:
        parts.extend([
            asset_meta.category, asset_meta.subcategory,
            asset_meta.name, asset_meta.description, asset_meta.tags,
        ])
    haystack = " ".join(p for p in parts if p).lower()
    if not haystack:
        return None
    if _word_match(haystack, _IMPACT_KEYWORDS):
        return "broad_abs"
    if _word_match(haystack, _HIGH_KEYWORDS):
        return "high_band"
    return None


def analyze_asset_timing_file(
    path: Path,
    *,
    category_hint: str | None = None,
    asset_meta: "AssetMetadata | None" = None,
) -> AssetTiming:
    """Analyze an on-disk audio asset's timing landmarks.

    Never raises on degenerate (silent / very short) input — surfaces a
    warning instead, so the index/QA layers can flag it without crashing.
    """
    audio, sr = _load_clip_audio(path, target_sr=None)
    channels = int(audio.shape[0]) if audio.ndim == 2 else 1
    mono = _to_mono(audio)
    n = int(mono.size)
    duration_ms = _samples_to_ms(n, sr)

    warnings: list[str] = []
    abs_mono = np.abs(mono)
    broad_peak_amp = float(abs_mono.max()) if n else 0.0
    broad_peak_ms = _samples_to_ms(int(np.argmax(abs_mono)), sr) if n else 0

    if broad_peak_amp < _SILENCE_FLOOR:
        warnings.append(
            "asset appears silent (peak below -40 dBFS); timing landmarks "
            "are unreliable",
        )

    # Attack: first sample above 20% of the broad peak.
    if broad_peak_amp > 0.0:
        attack_thresh = _ATTACK_FRAC * broad_peak_amp
        above = np.flatnonzero(abs_mono >= attack_thresh)
        attack_ms = _samples_to_ms(int(above[0]), sr) if above.size else 0
    else:
        attack_ms = 0

    # Tail: last sample above the silence floor.
    above_floor = np.flatnonzero(abs_mono >= _SILENCE_FLOOR)
    tail_ms = _samples_to_ms(int(above_floor[-1]), sr) if above_floor.size else 0

    # RMS in dBFS.
    if n:
        rms_lin = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        rms_db = 20.0 * np.log10(rms_lin) if rms_lin > 1e-12 else -120.0
    else:
        rms_db = -120.0

    high_band_peak_ms = _high_band_peak_ms(mono, sr, warnings)

    # Preferred peak selection.
    preference = _classify_peak_preference(category_hint, asset_meta)
    if preference == "high_band":
        if high_band_peak_ms is not None:
            preferred_peak_ms = high_band_peak_ms
            preferred_peak_kind: PeakKind = "high_band"
        else:
            preferred_peak_ms = broad_peak_ms
            preferred_peak_kind = "broad_abs"
            warnings.append(
                "high-pitched category prefers high_band peak, but it is "
                "unavailable; falling back to broad peak",
            )
    elif preference == "broad_abs":
        preferred_peak_ms = broad_peak_ms
        preferred_peak_kind = "broad_abs"
    else:
        preferred_peak_ms = broad_peak_ms
        preferred_peak_kind = "broad_abs"
        warnings.append(
            "category unknown; defaulting preferred peak to broad_abs",
        )

    return AssetTiming(
        duration_ms=duration_ms,
        sample_rate=int(sr),
        channels=channels,
        broad_peak_ms=broad_peak_ms,
        high_band_peak_ms=high_band_peak_ms,
        attack_ms=attack_ms,
        tail_ms=tail_ms,
        rms_db=round(float(rms_db), 2),
        preferred_peak_ms=preferred_peak_ms,
        preferred_peak_kind=preferred_peak_kind,
        warnings=warnings,
    )
