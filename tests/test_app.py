import io
import json
import socket
import zipfile

import numpy as np
import pandas as pd
import pytest
import wfdb
from streamlit.testing.v1 import AppTest

from app import SNR_CHANGE, compare_snr, export_experiment, snr_change_chart
import ecg_data
from ecg_data import BEAT_SYMBOLS, DATA_DIR, DATASET_URL, LICENSE_URL, RECORDS, load_segment, read_header
from signal_processing import METHODS

@pytest.fixture
def block_network(monkeypatch):
    def reject_network(*args, **kwargs):
        pytest.fail("Bundled ECG loading attempted to access the network")

    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    monkeypatch.setattr(socket.socket, "connect", reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_network)


@pytest.mark.parametrize("record", RECORDS)
def test_record_metadata_physical_samples_and_annotations(record, block_network):
    header = read_header(record)
    start, stop = 360, 3960
    segment = load_segment(record, 1, start, stop)
    assert (segment.fs, segment.unit, segment.lead) == (header.fs, header.signals[1].units, header.signals[1].name)
    assert segment.fs == 360 and segment.unit == "mV"
    assert segment.samples.shape == (stop - start,)
    assert np.all(np.isfinite(segment.samples))
    raw = wfdb.read_annotations(DATA_DIR / f"{record}.atr")
    expected = [index - start for index, symbol in zip(raw.sample, raw.symbol)
                if start <= index < stop and symbol in BEAT_SYMBOLS]
    assert expected
    np.testing.assert_array_equal(segment.beats, expected)


def test_missing_bundle_reports_the_record_without_network_fallback(tmp_path, monkeypatch, block_network):
    monkeypatch.setattr(ecg_data, "DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"Missing bundled ECG files: 100.hea, 100.dat, 100.atr"):
        read_header("100")


def test_dashboard_controls_recalculate_real_ecg():
    app = AppTest.from_file(DATA_DIR.parent / "app.py", default_timeout=30).run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 6
    assert next(card for card in app.metric if card.label == "SNR improvement").value
    baseline = app.dataframe[0].value
    assert len(baseline) == 5
    assert baseline.loc[0, "TP"] > 0
    mains = next(item for item in app.slider if item.label == "60 Hz interference amplitude (mV)")
    mains.set_value(0.80).run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.loc[1, "SNR (dB)"] < baseline.loc[1, "SNR (dB)"]
    updated = app.dataframe[0].value
    np.testing.assert_allclose(
        updated.loc[2:, SNR_CHANGE],
        updated.loc[2:, "SNR (dB)"] - updated.loc[1, "SNR (dB)"],
    )
    app.sidebar.selectbox[0].select("103")
    app.sidebar.selectbox[2].select(METHODS[2])
    app.selectbox(key="benchmark-noise").select("Combined noise")
    app.run()
    assert not app.exception and not app.error
    assert "Experimental Results" in [tab.label for tab in app.tabs]
    assert set(app.dataframe[1].value["Filter"]) == {"Unfiltered", *METHODS}
    assert any("medium combined noise" in item.value for item in app.markdown)
    assert any("MIT-BIH 103" in caption.value for caption in app.caption)
    assert len(app.get("download_button")) == 3


def test_snr_chart_uses_signed_changes_and_handles_perfect_noisy_reference():
    metrics = pd.DataFrame({
        "Signal": ["Original", "Noisy", *METHODS],
        "SNR (dB)": [np.inf, 10.0, 15.0, 7.0, 10.0],
    })
    chart = snr_change_chart(compare_snr(metrics))
    np.testing.assert_array_equal(chart.data[0].x, [5.0, -3.0, 0.0])
    assert len(set(chart.data[0].marker.color)) == 3
    metrics.loc[1, "SNR (dB)"] = np.inf
    metrics.loc[2, "SNR (dB)"] = np.inf
    chart = snr_change_chart(compare_snr(metrics))
    assert np.isnan(chart.data[0].x).all()
    assert [label.text for label in chart.layout.annotations] == ["—", "−∞ dB", "−∞ dB"]


def test_experiment_archive_contains_settings_metrics_and_markers():
    archive = export_experiment(
        {"record": "100", "seed": 42}, pd.DataFrame({"F1": [1.0]}),
        np.array([0.0, 0.1]), {"Original": np.array([0.1, 0.6])},
        {"Original": np.array([1])}, np.array([1]), np.array([False, True]),
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as result:
        assert json.loads(result.read("settings.json")) == {"record": "100", "seed": 42}
        assert pd.read_csv(result.open("metrics.csv"))["F1"].tolist() == [1.0]
        waveforms = pd.read_csv(result.open("waveforms.csv"))
        assert waveforms["Reference beat"].tolist() == [False, True]
        assert waveforms["Detected beat | Original"].tolist() == [False, True]
        notice = result.read("DATA_NOTICE.txt").decode("utf-8")
        assert DATASET_URL in notice and LICENSE_URL in notice
