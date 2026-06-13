"""Local-asset timing analysis for timeline placement.

Light-weight timing metadata for a SFX / music / ambience asset using only
numpy + scipy (already project dependencies), loaded through the shared
decoder :func:`dramatis.audio.timeline._load_clip_audio` (WAV via pedalboard,
MP3 via pydub). The point is to let an agent align an asset's *peak* — not
just its clip start — to a narrative anchor: e.g. land the apex of a laugh on
the narrator's stressed syllable.

Two peaks are reported:

- ``peak_ms`` — broadband, the instant of maximum absolute amplitude. Good for
  impacts / booms.
- ``high_peak_ms`` — the apex of a high-frequency band, for "high-pitched"
  events (a cackle, a whoosh, a shimmer) whose perceptual peak is *not* the
  loudest low-frequency sample. ``None`` when the clip is too short to filter
  or the band is above Nyquist.

Public API:
- :class:`AssetTiming` — Pydantic model with the extracted timing.
- :func:`analyze_asset_timing` — async, loads audio and computes timing.
- :func:`compute_asset_timing` — sync core (pure numpy), split for testability.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal as scipy_signal

from dramatis.audio.timeline import _load_clip_audio

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Attack = first sample whose |amplitude| crosses this fraction of the peak.
_ATTACK_FRACTION = 0.2
# High-band peak: a high-pass corner. Computed against each asset's ACTUAL
# Nyquist (never hard-coded) so non-24 kHz assets do not silently mis-detect.
_HIGH_BAND_HZ = 4000.0
_HIGH_BAND_ORDER = 4
# Smoothing window for the high-band amplitude envelope (peak picking).
_ENVELOPE_MS = 5.0
# Below this many samples the IIR filter padding is unreliable; skip the band.
_MIN_FILTER_SAMPLES = 64


class AssetTiming(BaseModel):
    """Timing fingerprint of a single local audio asset."""

    duration_ms: int = Field(description="Total length of the asset (ms).")
    peak_ms: int = Field(
        description="Time of maximum absolute amplitude, broadband (ms).",
    )
    high_peak_ms: int | None = Field(
        default=None,
        description=(
            "Time of the high-frequency-band amplitude peak (ms) — the apex "
            "of a 'high-pitched' event. None if the clip is too short to "
            "filter or the band sits above Nyquist."
        ),
    )
    attack_ms: int = Field(
        description=(
            "First time the signal crosses 20%% of the peak amplitude (ms)."
        ),
    )
    tail_ms: int = Field(
        description="Time from the broadband peak to the end (duration - peak).",
    )
    rms_db: float = Field(description="Full-file RMS level (dBFS).")
    channels: int = Field(description="Channel count of the source file.")
    sample_rate: int = Field(description="Native sample rate of the source (Hz).")
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal issues (silent file, band skipped, etc.).",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Collapse (channels, samples) → (samples,) float32.

    ``_load_clip_audio`` guarantees a (channels, samples) layout, so the mono
    mix is always over axis 0. (A shape heuristic would mis-mix a degenerate
    clip with fewer samples than channels.)
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return arr.mean(axis=0).astype(np.float32, copy=False)


def _safe_db(power: float) -> float:
    """Linear power → dB with a silence floor (matches voice_analysis)."""
    if power <= 1e-12:
        return -120.0
    return float(10.0 * math.log10(power))


def _samples_to_ms(sample_index: int, sr: int) -> int:
    if sr <= 0:
        return 0
    return int(round(sample_index / sr * 1000.0))


def _high_band_peak_ms(
    mono: np.ndarray, sr: int,
) -> tuple[int | None, list[str]]:
    """Locate the high-frequency-band amplitude peak.

    Returns (peak_ms | None, warnings). Fails soft: any filtering problem
    yields ``None`` plus a warning rather than raising — this module never
    crashes the index build over one odd asset.
    """
    warnings: list[str] = []
    if sr <= 0 or mono.size < _MIN_FILTER_SAMPLES:
        warnings.append(
            "clip too short for high-band analysis; high_peak_ms unavailable",
        )
        return None, warnings

    nyquist = sr / 2.0
    # Clamp against the ASSET's real Nyquist, not a hard-coded 24 kHz.
    if _HIGH_BAND_HZ >= nyquist - 1.0:
        warnings.append(
            f"high-band corner {_HIGH_BAND_HZ:.0f} Hz >= Nyquist "
            f"({nyquist:.0f} Hz) for sr={sr}; high_peak_ms unavailable",
        )
        return None, warnings

    try:
        sos = scipy_signal.butter(
            _HIGH_BAND_ORDER,
            _HIGH_BAND_HZ / nyquist,
            btype="highpass",
            output="sos",
        )
        filtered = scipy_signal.sosfiltfilt(sos, mono.astype(np.float64))
    except Exception as exc:  # noqa: BLE001 — fail soft, never crash the build
        warnings.append(f"high-band filtering failed ({exc}); used broadband peak only")
        return None, warnings

    envelope = np.abs(filtered)
    win = max(1, int(round(sr * _ENVELOPE_MS / 1000.0)))
    if win % 2 == 0:
        # An even kernel with np.convolve(mode="same") is asymmetric and
        # biases argmax ~win/2 samples early; force odd to keep it centered.
        win += 1
    if win > 1 and envelope.size >= win:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        envelope = np.convolve(envelope, kernel, mode="same")

    if not np.any(envelope > 1e-9):
        warnings.append("high band is silent; high_peak_ms unavailable")
        return None, warnings

    return _samples_to_ms(int(np.argmax(envelope)), sr), warnings


# ---------------------------------------------------------------------------
# Core + public API
# ---------------------------------------------------------------------------


def compute_asset_timing(
    audio: np.ndarray, sr: int,
) -> AssetTiming:
    """Pure-NumPy timing extraction. Split from the async wrapper for tests.

    ``audio`` is (channels, samples) float32 as returned by
    :func:`_load_clip_audio`; ``sr`` is its native sample rate.
    """
    arr = np.asarray(audio, dtype=np.float32)
    channels = int(arr.shape[0]) if arr.ndim == 2 else 1
    mono = _to_mono(arr)
    n = int(mono.size)
    duration_ms = _samples_to_ms(n, sr)

    warnings: list[str] = []

    if n == 0:
        warnings.append("empty asset (no samples)")
        return AssetTiming(
            duration_ms=0, peak_ms=0, high_peak_ms=None, attack_ms=0,
            tail_ms=0, rms_db=-120.0, channels=channels,
            sample_rate=int(sr), warnings=warnings,
        )

    abs_mono = np.abs(mono)
    peak_idx = int(np.argmax(abs_mono))
    peak_amp = float(abs_mono[peak_idx])
    peak_ms = _samples_to_ms(peak_idx, sr)

    if peak_amp <= 1e-9:
        warnings.append("silent asset (peak below noise floor)")
        attack_ms = 0
    else:
        threshold = _ATTACK_FRACTION * peak_amp
        above = np.flatnonzero(abs_mono >= threshold)
        attack_ms = _samples_to_ms(int(above[0]), sr) if above.size else 0

    tail_ms = max(0, duration_ms - peak_ms)
    rms_db = _safe_db(float(np.mean(mono.astype(np.float64) ** 2)))

    high_peak_ms, high_warnings = _high_band_peak_ms(mono, sr)
    warnings.extend(high_warnings)

    return AssetTiming(
        duration_ms=duration_ms,
        peak_ms=peak_ms,
        high_peak_ms=high_peak_ms,
        attack_ms=attack_ms,
        tail_ms=tail_ms,
        rms_db=rms_db,
        channels=channels,
        sample_rate=int(sr),
        warnings=warnings,
    )


async def analyze_asset_timing(audio_path: Path) -> AssetTiming:
    """Extract timing metadata from a local asset on disk.

    Audio is loaded at its NATIVE sample rate (no resampling — timing must
    reflect the real file) via the shared loader. Heavy numeric work runs in
    a worker thread so this co-exists with async tool pipelines.
    """

    def _run() -> AssetTiming:
        audio, sr = _load_clip_audio(audio_path, target_sr=None)
        return compute_asset_timing(audio, sr)

    return await asyncio.to_thread(_run)


__all__ = [
    "AssetTiming",
    "analyze_asset_timing",
    "compute_asset_timing",
]
