import numpy as np
import pytest

from signal_processing import (
    METHODS, FilterSettings, amplitude_spectrum, apply_filter, detect_r_peaks,
    heart_rate, inject_noise, moving_window_samples, quality_metrics, score_beats,
)

FS = 360


def test_noise_seed_and_zero_noise():
    reference = np.zeros(FS * 5)
    injected = inject_noise(reference, FS, 0.2, 0.1, 0.15, 42)
    np.testing.assert_array_equal(injected, inject_noise(reference, FS, 0.2, 0.1, 0.15, 42))
    assert not np.array_equal(injected, inject_noise(reference, FS, 0.2, 0.1, 0.15, 43))
    np.testing.assert_array_equal(reference, inject_noise(reference, FS, 0, 0, 0, 42))


@pytest.mark.parametrize("count", [FS * 5, FS * 5 + 1])
def test_fft_recovers_bin_centered_amplitude(count):
    target_bin = 300
    samples = 2 + 0.4 * np.sin(2 * np.pi * target_bin * np.arange(count) / count)
    frequencies, amplitude = amplitude_spectrum(samples, FS)
    assert np.argmax(amplitude) == target_bin
    assert frequencies[target_bin] == pytest.approx(target_bin * FS / count)
    assert amplitude[target_bin] == pytest.approx(0.4)


def test_notch_rejects_60_hz_and_preserves_10_hz():
    time = np.arange(FS * 10) / FS
    wanted = np.sin(2 * np.pi * 10 * time)
    received = wanted + np.sin(2 * np.pi * 60 * time)
    filtered = apply_filter(received, FS, METHODS[0], FilterSettings())
    np.testing.assert_allclose(filtered[FS:-FS], wanted[FS:-FS], atol=0.005)


def test_bandpass_removes_dc_and_attenuates_90_hz():
    time = np.arange(FS * 10) / FS
    wanted = np.sin(2 * np.pi * 10 * time)
    filtered = apply_filter(2 + wanted + np.sin(2 * np.pi * 90 * time), FS,
                            METHODS[1], FilterSettings(2, 30))
    np.testing.assert_allclose(filtered[FS:-FS], wanted[FS:-FS], atol=0.005)


def test_moving_average_preserves_dc_and_centers_impulse():
    window = moving_window_samples(FS, 25)
    assert window == 9
    impulse = np.zeros(101)
    impulse[50] = 1
    filtered = apply_filter(impulse, FS, METHODS[2], FilterSettings())
    np.testing.assert_allclose(filtered[46:55], np.full(9, 1 / 9))
    assert np.count_nonzero(filtered) == 9
    np.testing.assert_array_equal(
        apply_filter(np.ones(101), FS, METHODS[2], FilterSettings()), np.ones(101)
    )


def test_quality_metrics():
    reference = np.array([-1.0, 1.0, -1.0, 1.0])
    metrics = quality_metrics(reference, reference + 0.1)
    assert metrics["SNR (dB)"] == pytest.approx(20)
    assert metrics["RMSE"] == pytest.approx(0.1)
    assert quality_metrics(reference, reference)["SNR (dB)"] == np.inf


def test_matching_is_one_to_one_and_includes_tolerance_boundary():
    scores = score_beats(np.array([100, 300, 500]), np.array([64, 102, 336, 537]), FS)
    assert (scores["TP"], scores["FP"], scores["FN"]) == (2, 2, 1)
    assert scores["Precision"] == pytest.approx(0.5)
    assert scores["Recall"] == pytest.approx(2 / 3)
    assert scores["F1"] == pytest.approx(4 / 7)
    # Matching the closer first pair instead would lose the second match.
    assert score_beats(np.array([100, 150]), np.array([70, 115]), FS)["TP"] == 2


def test_undefined_scores_and_heart_rate():
    empty = np.array([], dtype=int)
    assert np.isnan(score_beats(empty, empty, FS)["F1"])
    assert score_beats(np.array([100]), empty, FS)["F1"] == 0
    assert np.isnan(heart_rate(np.array([100]), FS))
    assert heart_rate(np.array([100, 460, 820]), FS) == 60


def test_detector_handles_inverted_peaks_and_flat_input():
    time = np.arange(FS * 8) / FS
    beats = np.arange(1, 8)
    samples = -np.exp(-0.5 * ((time[:, None] - beats) / 0.018) ** 2).sum(axis=1)
    np.testing.assert_allclose(detect_r_peaks(samples, FS), beats * FS, atol=2)
    assert len(detect_r_peaks(np.zeros_like(samples), FS)) == 0
