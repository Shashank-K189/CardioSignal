import numpy as np
import pandas as pd
import pytest

from app import benchmark_chart
from ecg_data import ECGSegment, RECORDS
from experiments import (
    DETAIL_FILE, INTENSITIES, NOISE_TYPES, RESULTS_DIR, SUMMARY_FILE, TREATMENTS,
    WINDOW_SECONDS, WINDOW_STARTS, band_error_power, noise_cases, score_window, summarize,
)


@pytest.mark.parametrize("length", [6840, 6841])
def test_band_energy_sums_to_time_domain_mse(length):
    fs = 360
    time = np.arange(length) / fs
    error = 0.4 + 0.2 * np.sin(2 * np.pi * 10 * time) + 0.1 * np.sin(2 * np.pi * 60 * time)
    np.testing.assert_allclose(sum(band_error_power(error, fs)), np.mean(error**2))
    if length == 6840:
        np.testing.assert_allclose(band_error_power(error, fs), [0.16, 0.02, 0.005])


def test_design_uses_nonoverlapping_windows_and_correct_repeats():
    assert all(right - left >= WINDOW_SECONDS for left, right in zip(WINDOW_STARTS, WINDOW_STARTS[1:]))
    cases = list(noise_cases())
    assert len(cases) == 18
    for noise, level, active, seed in cases:
        expected = INTENSITIES[level]
        if noise != NOISE_TYPES[-1]:
            expected = tuple(value if index == NOISE_TYPES.index(noise) else 0
                             for index, value in enumerate(expected))
        assert active == expected
        assert bool(active[1]) == (seed is not None)


def test_paired_window_scoring_is_repeatable_and_error_terms_reconcile():
    fs = 360
    time = np.arange(WINDOW_SECONDS * fs) / fs
    beat_times = np.arange(1, WINDOW_SECONDS)
    samples = 0.3 + np.exp(-0.5 * ((time[:, None] - beat_times) / 0.018)**2).sum(axis=1)
    segment = ECGSegment(samples, fs, "mV", "MLII", 0, beat_times * fs)
    results = pd.DataFrame(score_window(segment, "100", 0))
    pd.testing.assert_frame_equal(results, pd.DataFrame(score_window(segment, "100", 0)))
    baseline = results[results["filter"] == "Unfiltered"]
    assert (baseline["snr_improvement_db"] == 0).all()
    assert (results["reference_hr_bpm"] == 60).all()
    np.testing.assert_allclose(results["hr_absolute_error_bpm"], results["hr_error_bpm"].abs())
    band_sum = results[["error_below_0_5hz_mv2", "error_0_5_to_40hz_mv2", "error_above_40hz_mv2"]].sum(axis=1)
    decomposition = results.filter(like="clean_filter_error_").sum(axis=1)
    decomposition += results["residual_injected_noise_mv2"] + results["twice_error_cross_term_mv2"]
    np.testing.assert_allclose(results["rmse_mv"] ** 2, band_sum)
    np.testing.assert_allclose(results["rmse_mv"] ** 2, decomposition)
    paired = results.groupby(["noise_type", "intensity", "root_seed"], dropna=False)
    assert (paired.size() == len(TREATMENTS)).all()
    assert (paired["input_snr_db"].nunique() == 1).all()
    assert (paired["seed"].nunique() <= 1).all()


def test_saved_results_and_plot_match_measured_trials():
    trials = pd.read_csv(RESULTS_DIR / DETAIL_FILE)
    summary = pd.read_csv(RESULTS_DIR / SUMMARY_FILE)
    assert len(trials) == len(RECORDS) * len(WINDOW_STARTS) * len(list(noise_cases())) * len(TREATMENTS)
    assert not trials.duplicated(["record", "start_s", "noise_type", "intensity", "seed", "filter"]).any()
    pd.testing.assert_frame_equal(summary, summarize(trials))
    grouped = summary[summary["noise_type"] == NOISE_TYPES[0]]
    chart = benchmark_chart(grouped, "snr_improvement_db", profile=True)
    assert tuple(chart.data[1].x) == tuple(INTENSITIES)
    measured = grouped[grouped["filter"] == TREATMENTS[1]]["snr_improvement_db_mean"]
    np.testing.assert_allclose(chart.data[1].y, measured)
