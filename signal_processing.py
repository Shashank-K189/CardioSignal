"""Deterministic ECG experiments, with amplitudes in the input lead's units."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

METHODS = ("60 Hz notch", "Butterworth band-pass", "Moving average")
MAINS_HZ = 60.0
DRIFT_HZ = 0.33
NOTCH_Q = 30.0
MATCH_SECONDS = 0.10
EDGE_SECONDS = 0.50


@dataclass(frozen=True)
class FilterSettings:
    low_hz: float = 0.5
    high_hz: float = 40.0
    order: int = 3
    window_ms: float = 25.0


def inject_noise(reference, fs, mains_amplitude, gaussian_std, drift_amplitude, seed):
    time = np.arange(len(reference)) / fs
    return (
        reference
        + mains_amplitude * np.sin(2 * np.pi * MAINS_HZ * time)
        + np.random.default_rng(seed).normal(0, gaussian_std, len(reference))
        + drift_amplitude * np.sin(2 * np.pi * DRIFT_HZ * time)
    )


def moving_window_samples(fs, window_ms):
    return max(1, 2 * round((fs * window_ms / 1000 - 1) / 2) + 1)


def apply_filter(samples, fs, method, settings):
    if method == METHODS[0]:
        b, a = signal.iirnotch(MAINS_HZ, NOTCH_Q, fs)
        return signal.filtfilt(b, a, samples)
    if method == METHODS[1]:
        sos = signal.butter(
            settings.order, (settings.low_hz, settings.high_hz),
            btype="bandpass", fs=fs, output="sos",
        )
        return signal.sosfiltfilt(sos, samples)
    if method == METHODS[2]:
        size = moving_window_samples(fs, settings.window_ms)
        return ndimage.uniform_filter1d(samples, size, mode="reflect")
    raise ValueError(f"Unknown filter {method!r}")


def amplitude_spectrum(samples, fs):
    """One-sided, coherent-gain-corrected amplitude after demeaning and Hann taper."""
    count = len(samples)
    window = signal.windows.hann(count, sym=False)
    amplitude = np.abs(np.fft.rfft((samples - np.mean(samples)) * window)) / window.sum()
    amplitude[1:] *= 2
    if count % 2 == 0:
        amplitude[-1] /= 2
    return np.fft.rfftfreq(count, 1 / fs), amplitude


def detect_r_peaks(samples, fs):
    """Find QRS candidates in a fixed detector band, then localize either polarity."""
    sos = signal.butter(2, (5, 20), btype="bandpass", fs=fs, output="sos")
    magnitude = np.abs(signal.sosfiltfilt(sos, samples))
    # Score sustained QRS activity so one sharp sample does not define a candidate.
    envelope = ndimage.uniform_filter1d(magnitude, max(1, round(0.08 * fs)))
    floor = np.median(envelope)
    spread = np.percentile(envelope, 95) - floor
    if spread <= np.finfo(float).eps:
        return np.array([], dtype=int)
    candidates, _ = signal.find_peaks(
        envelope, distance=max(1, round(0.25 * fs)),
        height=floor + 0.35 * spread, prominence=0.20 * spread,
    )
    radius = round(0.08 * fs)
    peaks = []
    for center in candidates:
        left = max(0, center - radius)
        right = min(len(samples), center + radius + 1)
        peaks.append(left + np.argmax(magnitude[left:right]))
    return np.unique(np.asarray(peaks, dtype=int))


def heart_rate(peaks, fs):
    """Convert the median detected interbeat interval to beats per minute."""
    return 60 * fs / np.median(np.diff(peaks)) if len(peaks) >= 2 else np.nan


def quality_metrics(reference, measured):
    """Compare against the recorded waveform, excluding its DC from SNR numerator."""
    error_power = np.mean(np.square(measured - reference))
    reference_power = np.var(reference)
    if error_power == 0:
        snr = np.inf if reference_power > 0 else np.nan
    else:
        snr = 10 * np.log10(reference_power / error_power) if reference_power > 0 else -np.inf
    return {"SNR (dB)": snr, "RMSE": np.sqrt(error_power)}


def score_beats(reference, detected, fs, tolerance_seconds=MATCH_SECONDS):
    """Match sorted peaks one-to-one in time, maximizing the number of pairs."""
    tolerance = tolerance_seconds * fs
    ref_index = det_index = matches = 0
    while ref_index < len(reference) and det_index < len(detected):
        offset = detected[det_index] - reference[ref_index]
        if offset < -tolerance:
            det_index += 1
        elif offset > tolerance:
            ref_index += 1
        else:
            matches += 1
            ref_index += 1
            det_index += 1
    fp = len(detected) - matches
    fn = len(reference) - matches
    return {
        "TP": matches, "FP": fp, "FN": fn,
        "Precision": matches / len(detected) if len(detected) else np.nan,
        "Recall": matches / len(reference) if len(reference) else np.nan,
        "F1": 2 * matches / (2 * matches + fp + fn) if matches + fp + fn else np.nan,
    }
