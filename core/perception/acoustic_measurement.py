"""Measurements of a bounded captured mono signal, separate from transcription."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

_LEVEL_SCALE = 1_000_000  # millionths of digital full scale


@dataclass(frozen=True, slots=True)
class AcousticMeasurement:
    sample_rate: int
    sample_count: int
    rms: tuple[int, int]
    peak: tuple[int, int]
    spectral_band_hz: tuple[int, int] | None
    spectral_windows: int
    capture_sha256: str

    def intervals(self) -> dict[str, list[int]]:
        """Integer intervals suitable for matching against measured state regions."""
        fields = {
            "sample_rate_hz": [self.sample_rate, self.sample_rate],
            "sample_count": [self.sample_count, self.sample_count],
            "rms_micro_full_scale": list(self.rms),
            "peak_micro_full_scale": list(self.peak),
        }
        if self.spectral_band_hz is not None:
            fields["dominant_spectral_band_hz"] = list(self.spectral_band_hz)
        return fields


def _level(value: float) -> tuple[int, int]:
    scaled = value * _LEVEL_SCALE
    return math.floor(scaled), math.ceil(scaled)


def measure_acoustic_signal(samples: np.ndarray, rate: int) -> AcousticMeasurement | None:
    """Read the digital samples. A narrow band is reported only if it recurs.

    A frequency interval describes a dominant spectral region of the
    capture. Sample levels use digital full scale, without assuming a
    calibrated microphone sensitivity or acoustic pressure.
    """
    if (type(rate) is not int or not 8_000 <= rate <= 192_000
            or not isinstance(samples, np.ndarray) or samples.ndim != 1
            or samples.dtype.kind != "f" or not 1 <= samples.size <= rate * 10
            or not np.isfinite(samples).all()):
        return None
    # Use a fixed representation of the actual normalized samples for the
    # capture identity. The caller retains the measurement, not the samples.
    signal = np.ascontiguousarray(samples, dtype="<f8")
    peak = float(np.max(np.abs(signal)))
    if peak > 1.000001:
        return None
    rms = math.sqrt(float(np.mean(signal * signal)))
    digest = hashlib.sha256(rate.to_bytes(4, "big") + signal.tobytes()).hexdigest()
    width = min(rate // 4, signal.size // 2)
    band = None
    measured = 0
    if width >= rate // 16:
        windows = signal.size // width
        indices = np.linspace(0, windows - 1, min(8, windows), dtype=int)
        taper = np.hanning(width)
        peaks = []
        for index in indices:
            patch = signal[index * width:(index + 1) * width]
            power = np.abs(np.fft.rfft((patch - np.mean(patch)) * taper)) ** 2
            power[0] = 0.0  # the mean offset is not a sound frequency
            measured += 1
            total = float(power.sum())
            dominant = int(power.argmax())
            if total <= 1e-20:
                break
            strength = float(power[dominant])
            rival = max(float(power[:max(0, dominant - 1)].max(initial=0)),
                        float(power[dominant + 2:].max(initial=0)))
            # Retain no narrow band for diffuse energy or competing peaks.
            if strength < 0.15 * total or strength < 2 * rival:
                break
            peaks.append(dominant)
        if len(peaks) == len(indices) and len(peaks) >= 2 and max(peaks) - min(peaks) <= 1:
            # Enclose the measured peak bins, including one adjacent bin
            # for the finite window resolution, bounded by Nyquist.
            band = (max(0, (min(peaks) - 1) * rate // width),
                    min(rate // 2, math.ceil((max(peaks) + 1) * rate / width)))
    return AcousticMeasurement(rate, len(signal), _level(rms), _level(peak), band, measured, digest)


def acoustic_claim_values(intervals: dict[str, list[int]]) -> dict[str, int | bool]:
    """Project only bounded, declared digital measurements into scalar claims."""
    required = {"sample_rate_hz", "sample_count", "rms_micro_full_scale", "peak_micro_full_scale"}
    spectral = "dominant_spectral_band_hz"
    if (not isinstance(intervals, dict) or not required <= intervals.keys()
            or intervals.keys() - (required | {spectral})):
        return {}
    if any(not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair)
           or not 0 <= pair[0] <= pair[1] <= 2_000_000 for pair in intervals.values()):
        return {}
    rate, rate_upper = intervals["sample_rate_hz"]
    count, count_upper = intervals["sample_count"]
    rms, rms_upper = intervals["rms_micro_full_scale"]
    peak, peak_upper = intervals["peak_micro_full_scale"]
    if (not 8_000 <= rate == rate_upper <= 192_000
            or not 1 <= count == count_upper <= 10 * rate
            or rms > peak or rms_upper > peak_upper or peak_upper > _LEVEL_SCALE + 1
            or (spectral in intervals and intervals[spectral][1] > rate // 2)):
        return {}
    values = {f"audio.{name}.{bound}": value for name, pair in intervals.items()
              for bound, value in zip(("lower", "upper"), pair, strict=True)}
    values["audio.dominant_spectral_band_available"] = spectral in intervals
    return values


def resample_mono(samples: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """Convert a digital mono signal to the consumer's declared sample rate."""
    if type(rate) is not int or type(target_rate) is not int or min(rate, target_rate) < 1:
        raise ValueError("sample rates must be positive integers")
    if rate == target_rate:
        return np.asarray(samples, dtype=np.float32)
    from scipy.signal import resample_poly

    divisor = math.gcd(rate, target_rate)
    return resample_poly(np.asarray(samples, dtype=np.float32), target_rate // divisor, rate // divisor)
