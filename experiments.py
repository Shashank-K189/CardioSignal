"""Run the fixed CardioSignal bench experiment and write measured CSVs."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_data import DATASET_URL, LICENSE_URL, RECORDS, load_segment, read_header
from signal_processing import (
    DRIFT_HZ, EDGE_SECONDS, MAINS_HZ, MATCH_SECONDS, METHODS, NOTCH_Q, FilterSettings,
    apply_filter, detect_r_peaks, heart_rate, inject_noise, moving_window_samples,
    quality_metrics, score_beats,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DETAIL_FILE = "systematic_trials.csv"
SUMMARY_FILE = "systematic_summary.csv"
WINDOW_STARTS = (0, 300, 600, 900, 1200, 1500)
WINDOW_SECONDS = 20
ROOT_SEEDS = (42, 314159)
NOISE_TYPES = ("60 Hz interference", "Gaussian noise", "Baseline drift", "Combined noise")
INTENSITIES = {
    "Low": (0.05, 0.02, 0.05),
    "Medium": (0.20, 0.08, 0.20),
    "High": (0.50, 0.20, 0.50),
}
TREATMENTS = ("Unfiltered", *METHODS)
SETTINGS = FilterSettings()
OUTCOMES = {
    "snr_improvement_db": "SNR improvement (dB)",
    "rmse_mv": "RMSE (mV)",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "hr_absolute_error_bpm": "Absolute heart rate error (bpm)",
}


def noise_cases():
    """Repeat the stochastic conditions only, with paired seeds across intensities."""
    for noise_type, (level, amplitudes) in product(NOISE_TYPES, INTENSITIES.items()):
        combined = noise_type == NOISE_TYPES[-1]
        active = tuple(value if combined or index == NOISE_TYPES.index(noise_type) else 0.0
                       for index, value in enumerate(amplitudes))
        for root_seed in ROOT_SEEDS if active[1] else (None,):
            yield noise_type, level, active, root_seed


def band_error_power(error, fs):
    """Exact Parseval split of the scored window into disjoint FFT bins."""
    size = len(error)
    frequencies = np.fft.rfftfreq(size, 1 / fs)
    power = np.abs(np.fft.rfft(error) / size) ** 2
    power[1:] *= 2
    if size % 2 == 0:
        power[-1] /= 2
    low = frequencies < SETTINGS.low_hz
    high = frequencies > SETTINGS.high_hz
    return power[low].sum(), power[~(low | high)].sum(), power[high].sum()


def score_window(segment, record, start_s):
    """Evaluate every condition on one physical MLII window."""
    original, fs = segment.samples, segment.fs
    if segment.unit != "mV" or segment.lead != "MLII" or not np.isfinite(original).all():
        raise ValueError(f"Expected finite MLII samples in mV for record {record}, {start_s} s")
    trim = round(EDGE_SECONDS * fs)
    interior = slice(trim, len(original) - trim)
    reference = segment.beats[(segment.beats >= trim) & (segment.beats < len(original) - trim)]
    reference_hr = heart_rate(reference, fs)
    clean_outputs = {method: apply_filter(original, fs, method, SETTINGS) for method in METHODS}
    clean_outputs["Unfiltered"] = original
    reference_signal = original[interior]
    clean_errors = {method: values[interior] - reference_signal for method, values in clean_outputs.items()}
    clean_powers = {method: band_error_power(error, fs) for method, error in clean_errors.items()}

    for noise_type, level, amplitudes, root_seed in noise_cases():
        seed = None if root_seed is None else int(
            np.random.SeedSequence([root_seed, int(record), start_s]).generate_state(1)[0]
        )
        noisy = inject_noise(original, fs, *amplitudes, seed=0 if seed is None else seed)
        noisy_snr = quality_metrics(reference_signal, noisy[interior])["SNR (dB)"]
        input_band_mse = band_error_power(noisy[interior] - reference_signal, fs)[1]
        for method in TREATMENTS:
            output = noisy if method == "Unfiltered" else apply_filter(noisy, fs, method, SETTINGS)
            scored = output[interior]
            quality = quality_metrics(reference_signal, scored)
            beats = detect_r_peaks(output, fs)
            beats = beats[(beats >= trim) & (beats < len(original) - trim)]
            detection = score_beats(reference, beats, fs)
            bpm = heart_rate(beats, fs)
            hr_error = bpm - reference_hr
            error = scored - reference_signal
            low, mid, high = band_error_power(error, fs)
            clean_low, clean_mid, clean_high = clean_powers[method]
            residual = scored - clean_outputs[method][interior]
            yield {
                "record": record, "lead": segment.lead, "unit": segment.unit, "fs_hz": fs,
                "start_s": start_s, "start_sample": segment.start_sample,
                "sample_count": len(original), "window_s": len(original) / fs,
                "trim_samples_per_end": trim, "match_tolerance_ms": MATCH_SECONDS * 1000,
                "noise_type": noise_type, "intensity": level, "root_seed": root_seed, "seed": seed,
                "mains_hz": MAINS_HZ, "mains_peak_mv": amplitudes[0],
                "gaussian_std_mv": amplitudes[1], "drift_hz": DRIFT_HZ, "drift_peak_mv": amplitudes[2],
                "filter": method, "notch_q": NOTCH_Q, "bandpass_low_hz": SETTINGS.low_hz,
                "bandpass_high_hz": SETTINGS.high_hz, "bandpass_prototype_order": SETTINGS.order,
                "moving_average_samples": moving_window_samples(fs, SETTINGS.window_ms),
                "input_snr_db": noisy_snr, "output_snr_db": quality["SNR (dB)"],
                "snr_improvement_db": quality["SNR (dB)"] - noisy_snr, "rmse_mv": quality["RMSE"],
                "tp": detection["TP"], "fp": detection["FP"], "fn": detection["FN"],
                "precision": detection["Precision"], "recall": detection["Recall"], "f1": detection["F1"],
                "reference_beats": len(reference), "detected_beats": len(beats),
                "reference_hr_bpm": reference_hr, "detected_hr_bpm": bpm,
                "hr_error_bpm": hr_error, "hr_absolute_error_bpm": abs(hr_error),
                "error_below_0_5hz_mv2": low, "error_0_5_to_40hz_mv2": mid, "error_above_40hz_mv2": high,
                "input_error_0_5_to_40hz_mv2": input_band_mse,
                "clean_filter_error_below_0_5hz_mv2": clean_low,
                "clean_filter_error_0_5_to_40hz_mv2": clean_mid,
                "clean_filter_error_above_40hz_mv2": clean_high,
                "clean_filter_mean_shift_mv": np.mean(clean_errors[method]),
                "residual_injected_noise_mv2": np.mean(residual**2),
                "twice_error_cross_term_mv2": 2 * np.mean(clean_errors[method] * residual),
            }


def summarize(trials):
    """Summarize equal-weight trials and pooled annotation counts by condition."""
    metrics = list(OUTCOMES)
    grouped = trials.groupby(["noise_type", "intensity", "filter"], sort=False)
    counts = grouped.size().rename("trials")
    stats = grouped[metrics].agg(["count", "mean", "std", "median", "min", "max"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    beats = grouped[["tp", "fp", "fn"]].sum()
    return counts.to_frame().join(stats).join(beats).reset_index().assign(
        dataset_url=DATASET_URL, dataset_license_url=LICENSE_URL,
    )


def run_experiments():
    rows = []
    for record in RECORDS:
        header = read_header(record)
        lead = next(index for index, channel in enumerate(header.signals) if channel.name == "MLII")
        for start in WINDOW_STARTS:
            first = round(start * header.fs)
            segment = load_segment(record, lead, first, first + round(WINDOW_SECONDS * header.fs))
            rows.extend(score_window(segment, record, start))
    trials = pd.DataFrame(rows).astype({"root_seed": "Int64", "seed": "Int64"}).assign(
        dataset_url=DATASET_URL, dataset_license_url=LICENSE_URL,
    )
    return trials, summarize(trials)


if __name__ == "__main__":
    detail, summary = run_experiments()
    RESULTS_DIR.mkdir(exist_ok=True)
    detail.to_csv(RESULTS_DIR / DETAIL_FILE, index=False, lineterminator="\n")
    summary.to_csv(RESULTS_DIR / SUMMARY_FILE, index=False, lineterminator="\n")
    print(f"Wrote {len(detail)} evaluations from {len(detail) // len(TREATMENTS)} inputs, "
          f"with {len(summary)} summary groups.")
