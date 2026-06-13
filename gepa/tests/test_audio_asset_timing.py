"""Tests for dramatis.audio.asset_timing — asset waveform timing analysis.

These exercise the deterministic DSP that Timeline Surgeon relies on to
land an asset's *peak* on a target anchor: broad full-band peak, an
optional high-band peak (for laughs/shrieks/sparkles), attack/tail, RMS,
and the category-driven preferred-peak selection.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from dramatis.audio.asset_timing import (
    AssetTiming,
    _classify_peak_preference,
    analyze_asset_timing_file,
)
from dramatis.audio.timeline import _write_wav

_SR = 44100


def _write_array_wav(path: Path, mono: np.ndarray, sr: int = _SR) -> None:
    """Write a mono float32 array to a WAV via the shared timeline writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(path, mono.astype(np.float32)[np.newaxis, :], sr)


def _tone(freq: float, n: int, sr: int = _SR, amp: float = 1.0) -> np.ndarray:
    t = np.arange(n) / sr
    return (amp * np.sin(2 * math.pi * freq * t)).astype(np.float32)


def _hann_burst(freq: float, center_ms: int, width_ms: int, sr: int = _SR,
                total_ms: int = 1000, amp: float = 1.0) -> np.ndarray:
    """A windowed sine burst centered at ``center_ms`` over a silent bed."""
    total = int(sr * total_ms / 1000)
    out = np.zeros(total, dtype=np.float32)
    w = int(sr * width_ms / 1000)
    start = int(sr * center_ms / 1000) - w // 2
    window = np.hanning(w).astype(np.float32)
    burst = window * _tone(freq, w, sr, amp)
    lo = max(0, start)
    out[lo:lo + w] = burst[: total - lo]
    return out


class TestBasicTiming:
    def test_duration_sample_rate_channels(self, tmp_path: Path):
        mono = _tone(440, _SR)  # 1.0s
        p = tmp_path / "tone.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert isinstance(t, AssetTiming)
        assert abs(t.duration_ms - 1000) <= 5
        assert t.sample_rate == _SR
        assert t.channels == 1

    def test_stereo_channels(self, tmp_path: Path):
        mono = _tone(440, _SR // 2)
        stereo = np.stack([mono, mono])
        p = tmp_path / "stereo.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(p, stereo, _SR)

        t = analyze_asset_timing_file(p)
        assert t.channels == 2

    def test_broad_peak_lands_on_loud_spike(self, tmp_path: Path):
        # Quiet bed with a single loud sample-region at 600 ms.
        mono = _hann_burst(200, center_ms=600, width_ms=40, amp=0.9)
        p = tmp_path / "spike.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert abs(t.broad_peak_ms - 600) <= 25

    def test_attack_precedes_peak(self, tmp_path: Path):
        mono = _hann_burst(300, center_ms=600, width_ms=120, amp=0.9)
        p = tmp_path / "attack.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert 0 <= t.attack_ms <= t.broad_peak_ms

    def test_rms_db_negative_for_quiet_signal(self, tmp_path: Path):
        mono = _tone(440, _SR, amp=0.1)
        p = tmp_path / "quiet.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert t.rms_db < 0.0
        assert t.rms_db > -60.0


class TestHighBandPeak:
    def test_high_band_peak_distinguishes_from_broad(self, tmp_path: Path):
        # Loud LOW-frequency thump at 200 ms; quieter HIGH-frequency
        # shriek at 700 ms. Broad peak should track the low thump; the
        # high-band peak should track the high shriek.
        low = _hann_burst(120, center_ms=200, width_ms=60, amp=0.95)
        high = _hann_burst(6000, center_ms=700, width_ms=60, amp=0.5)
        mono = low + high
        p = tmp_path / "twoband.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert abs(t.broad_peak_ms - 200) <= 40
        assert t.high_band_peak_ms is not None
        assert abs(t.high_band_peak_ms - 700) <= 40

    def test_high_band_unavailable_low_sample_rate(self, tmp_path: Path):
        # 4 kHz sample rate → Nyquist 2 kHz → no high band possible.
        sr = 4000
        mono = _tone(500, sr, sr=sr, amp=0.5)
        p = tmp_path / "lowsr.wav"
        _write_array_wav(p, mono, sr=sr)

        t = analyze_asset_timing_file(p)
        assert t.high_band_peak_ms is None
        assert any("high" in w.lower() for w in t.warnings)


class TestPreferredPeak:
    @pytest.fixture
    def two_band_asset(self, tmp_path: Path) -> Path:
        low = _hann_burst(120, center_ms=200, width_ms=60, amp=0.95)
        high = _hann_burst(6000, center_ms=700, width_ms=60, amp=0.5)
        p = tmp_path / "twoband.wav"
        _write_array_wav(p, low + high)
        return p

    def test_laugh_prefers_high_band(self, two_band_asset: Path):
        t = analyze_asset_timing_file(two_band_asset, category_hint="laugh")
        assert t.preferred_peak_kind == "high_band"
        assert t.preferred_peak_ms == t.high_band_peak_ms

    def test_impact_prefers_broad(self, two_band_asset: Path):
        t = analyze_asset_timing_file(two_band_asset, category_hint="impact boom")
        assert t.preferred_peak_kind == "broad_abs"
        assert t.preferred_peak_ms == t.broad_peak_ms

    def test_unknown_category_falls_back_to_broad_with_warning(
        self, two_band_asset: Path,
    ):
        t = analyze_asset_timing_file(two_band_asset, category_hint="mystery")
        assert t.preferred_peak_kind == "broad_abs"
        assert any("categor" in w.lower() for w in t.warnings)

    def test_high_pitched_but_no_high_band_falls_back(self, tmp_path: Path):
        # Laugh hint, but sample rate too low to compute a high band.
        sr = 4000
        mono = _tone(500, sr, sr=sr, amp=0.5)
        p = tmp_path / "lowsr_laugh.wav"
        _write_array_wav(p, mono, sr=sr)

        t = analyze_asset_timing_file(p, category_hint="shriek")
        assert t.preferred_peak_kind == "broad_abs"
        assert t.high_band_peak_ms is None
        assert any("high" in w.lower() for w in t.warnings)


class TestCategoryClassification:
    """Keyword routing must use word boundaries — an impact whose
    description merely contains the letters of a high-pitched keyword must
    not be misrouted to the high-band peak."""

    def test_impact_compound_not_misrouted_to_high(self):
        assert _classify_peak_preference("high-impact collision", None) == "broad_abs"

    def test_substring_not_matched_midword(self):
        # 'thigh' must not match the 'high' keyword.
        assert _classify_peak_preference("thigh slap", None) != "high_band"

    def test_laugh_still_high(self):
        assert _classify_peak_preference("a giant laugh", None) == "high_band"

    def test_high_pitched_compound_still_high(self):
        assert _classify_peak_preference("high-pitched shriek", None) == "high_band"

    def test_clean_impact_still_broad(self):
        assert _classify_peak_preference("cannon boom slam", None) == "broad_abs"


class TestDegenerate:
    def test_silent_file_does_not_crash(self, tmp_path: Path):
        mono = np.zeros(_SR, dtype=np.float32)
        p = tmp_path / "silent.wav"
        _write_array_wav(p, mono)

        t = analyze_asset_timing_file(p)
        assert t.duration_ms > 0
        assert t.rms_db <= -100.0
        assert t.warnings  # at least one warning about silence/peak
