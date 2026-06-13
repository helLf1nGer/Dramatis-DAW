"""Unit tests for local-asset timing analysis (dramatis.audio.asset_timing).

Mirrors the conventions in test_voice_analysis.py / test_audio_timeline.py:
synthetic signals decoded through the shared loader, deterministic sine
fixtures, and round-trips from both WAV (pedalboard) and MP3 (pydub) so the
two decode branches of ``_load_clip_audio`` are both exercised.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydub.generators import Sine

from dramatis.audio.asset_timing import (
    AssetTiming,
    _high_band_peak_ms,
    _to_mono,
    analyze_asset_timing,
    compute_asset_timing,
)
from dramatis.audio.timeline import _write_wav

_SR = 24_000


# ---------------------------------------------------------------------------
# Synthetic signal builders
# ---------------------------------------------------------------------------


def _gaussian_tone(
    sr: int,
    total_ms: float,
    freq: float,
    center_ms: float,
    width_ms: float,
    amp: float,
) -> np.ndarray:
    """A sine tone under a Gaussian amplitude envelope.

    The absolute peak lands ~``center_ms`` (the envelope apex coincides with
    the nearest sine crest), which makes ``peak_ms`` deterministic to within
    one period.
    """
    n = int(round(total_ms / 1000.0 * sr))
    t = np.arange(n) / sr
    env = np.exp(-0.5 * ((t - center_ms / 1000.0) / (width_ms / 1000.0)) ** 2)
    sig = amp * env * np.sin(2.0 * np.pi * freq * t)
    return sig.astype(np.float32)


def _two_tone(sr: int = _SR) -> np.ndarray:
    """A loud low-frequency thump early + a quieter high-frequency apex late.

    Broadband ``peak_ms`` must land on the loud low thump (~250 ms); the
    high-band peak must land on the high apex (~750 ms). This is the whole
    reason ``high_peak_ms`` exists.
    """
    low = _gaussian_tone(sr, 1000.0, 80.0, 250.0, 30.0, 0.9)
    high = _gaussian_tone(sr, 1000.0, 8000.0, 750.0, 30.0, 0.3)
    return (low + high).astype(np.float32)


# ---------------------------------------------------------------------------
# compute_asset_timing — the pure-numpy core
# ---------------------------------------------------------------------------


class TestComputeAssetTiming:
    def test_duration_peak_attack_on_enveloped_tone(self):
        sig = _gaussian_tone(_SR, 1000.0, 1000.0, 500.0, 50.0, 0.8)
        timing = compute_asset_timing(sig[np.newaxis, :], _SR)

        assert isinstance(timing, AssetTiming)
        assert timing.duration_ms == pytest.approx(1000, abs=2)
        # Peak rides the envelope apex at 500 ms (within one period).
        assert timing.peak_ms == pytest.approx(500, abs=10)
        # Attack precedes the peak and is strictly positive (envelope rises).
        assert 0 < timing.attack_ms < timing.peak_ms
        # tail = duration - peak, exactly (clamped at 0).
        assert timing.tail_ms == timing.duration_ms - timing.peak_ms
        assert timing.channels == 1
        assert timing.sample_rate == _SR
        assert timing.rms_db < 0.0

    def test_high_band_peak_differs_from_broadband_on_two_tone(self):
        sig = _two_tone(_SR)
        timing = compute_asset_timing(sig[np.newaxis, :], _SR)

        # Broadband peak = the loud low thump near 250 ms.
        assert timing.peak_ms == pytest.approx(250, abs=30)
        # High-band peak = the high apex near 750 ms — a *different* instant.
        assert timing.high_peak_ms is not None
        assert timing.high_peak_ms == pytest.approx(750, abs=40)
        assert abs(timing.high_peak_ms - timing.peak_ms) > 200
        # At 24 kHz the 4 kHz corner sits well below Nyquist — no clamp.
        assert not any("Nyquist" in w for w in timing.warnings)

    def test_nyquist_clamp_uses_real_sample_rate(self):
        # At 8 kHz, Nyquist is 4 kHz == the high-band corner, so the band is
        # above usable range and must be skipped (not silently zeroed). This
        # only behaves correctly because the clamp reads the asset's real sr.
        sig = _gaussian_tone(8_000, 200.0, 1500.0, 100.0, 20.0, 0.8)
        timing = compute_asset_timing(sig[np.newaxis, :], 8_000)

        assert timing.sample_rate == 8_000  # not hardcoded to 24 kHz
        assert timing.high_peak_ms is None
        assert any("Nyquist" in w for w in timing.warnings)
        # Broadband metrics still resolve.
        assert timing.duration_ms == pytest.approx(200, abs=2)
        assert timing.peak_ms > 0

    def test_short_clip_fails_soft(self):
        # Below the filter-padding floor: high band unavailable, broadband
        # metrics still computed, and crucially no exception.
        sig = _gaussian_tone(_SR, 1000.0, 4000.0, 0.0, 1.0, 0.5)[:40]
        timing = compute_asset_timing(sig[np.newaxis, :], _SR)

        assert timing.high_peak_ms is None
        assert any("too short" in w for w in timing.warnings)
        assert timing.duration_ms == pytest.approx(40 / _SR * 1000.0, abs=1)

    @pytest.mark.parametrize("n", [16, 40, 64, 96, 128])
    def test_short_clips_never_raise(self, n: int):
        sig = _two_tone(_SR)[:n]
        timing = compute_asset_timing(sig[np.newaxis, :], _SR)
        assert isinstance(timing, AssetTiming)
        assert timing.high_peak_ms is None or isinstance(timing.high_peak_ms, int)

    def test_empty_signal(self):
        timing = compute_asset_timing(np.zeros(0, dtype=np.float32), _SR)
        assert timing.duration_ms == 0
        assert timing.peak_ms == 0
        assert timing.high_peak_ms is None
        assert any("empty" in w for w in timing.warnings)

    def test_silent_signal(self):
        timing = compute_asset_timing(np.zeros((1, _SR), dtype=np.float32), _SR)
        assert timing.peak_ms == 0
        assert timing.attack_ms == 0
        assert timing.high_peak_ms is None
        assert any("silent asset" in w for w in timing.warnings)
        assert timing.rms_db == pytest.approx(-120.0)

    def test_stereo_channel_count(self):
        mono = _gaussian_tone(_SR, 300.0, 1000.0, 150.0, 30.0, 0.6)
        stereo = np.stack([mono, mono])  # (2, samples)
        timing = compute_asset_timing(stereo, _SR)
        assert timing.channels == 2


# ---------------------------------------------------------------------------
# _high_band_peak_ms — direct coverage of the band-limited branch
# ---------------------------------------------------------------------------


class TestToMono:
    def test_collapses_over_channel_axis(self):
        # (channels=2, samples=1) — the degenerate case a shape heuristic
        # mis-mixes. Per the (channels, samples) contract, mix over axis 0.
        arr = np.array([[0.5], [0.9]], dtype=np.float32)
        mono = _to_mono(arr)
        assert mono.shape == (1,)
        assert mono[0] == pytest.approx(0.7)

    def test_passthrough_1d(self):
        arr = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        assert np.array_equal(_to_mono(arr), arr)


class TestHighBandPeak:
    def test_too_short_returns_none_with_warning(self):
        peak, warnings = _high_band_peak_ms(np.zeros(10, dtype=np.float32), _SR)
        assert peak is None
        assert any("too short" in w for w in warnings)

    def test_above_nyquist_returns_none_with_warning(self):
        sig = _gaussian_tone(8_000, 200.0, 1500.0, 100.0, 20.0, 0.8)
        peak, warnings = _high_band_peak_ms(sig, 8_000)
        assert peak is None
        assert any("Nyquist" in w for w in warnings)

    def test_locates_high_apex(self):
        sig = _gaussian_tone(_SR, 1000.0, 8000.0, 600.0, 30.0, 0.5)
        peak, warnings = _high_band_peak_ms(sig, _SR)
        assert peak is not None
        assert peak == pytest.approx(600, abs=40)


# ---------------------------------------------------------------------------
# analyze_asset_timing — the async file round-trip through _load_clip_audio
# ---------------------------------------------------------------------------


class TestAnalyzeAssetTimingAsync:
    async def test_roundtrip_from_wav(self, tmp_path: Path):
        # Written at 24 kHz: proves sample_rate is read from the file, not
        # the renderer's 44.1 kHz default or a hardcoded constant.
        path = tmp_path / "two_tone.wav"
        _write_wav(path, _two_tone(_SR), _SR)

        timing = await analyze_asset_timing(path)

        assert timing.sample_rate == _SR
        assert timing.channels == 1
        assert timing.duration_ms == pytest.approx(1000, abs=5)
        assert timing.peak_ms == pytest.approx(250, abs=30)
        assert timing.high_peak_ms is not None
        assert timing.high_peak_ms == pytest.approx(750, abs=40)

    async def test_roundtrip_from_mp3(self, tmp_path: Path):
        # The pydub branch of _load_clip_audio. MP3 must decode and analyze —
        # no "unsupported" return. Sine() defaults to 44.1 kHz mono.
        path = tmp_path / "tone.mp3"
        path.parent.mkdir(parents=True, exist_ok=True)
        Sine(2000).to_audio_segment(duration=500).apply_gain(-6).export(
            str(path), format="mp3",
        )

        timing = await analyze_asset_timing(path)

        assert timing.sample_rate == 44_100  # read from the file
        assert timing.channels == 1
        # Lossy encode pads slightly; keep the bound generous but real.
        assert 460 <= timing.duration_ms <= 640
        assert timing.peak_ms >= 0
        assert timing.rms_db < 0.0
