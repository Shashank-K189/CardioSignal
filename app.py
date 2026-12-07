"""Streamlit entry point for the CardioSignal ECG experiment."""

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecg_data import DATA_NOTICE, DATASET, DATASET_URL, LICENSE_URL, RECORDS, load_segment, read_header
from experiments import (
    DETAIL_FILE, INTENSITIES, NOISE_TYPES, OUTCOMES, RESULTS_DIR, SUMMARY_FILE, TREATMENTS,
)
from signal_processing import (
    DRIFT_HZ, EDGE_SECONDS, MAINS_HZ, MATCH_SECONDS, METHODS, NOTCH_Q,
    FilterSettings, amplitude_spectrum, apply_filter, detect_r_peaks,
    heart_rate, inject_noise, moving_window_samples, quality_metrics, score_beats,
)

COLORS = ("#81B8FF", "#FFD185", "#5CE1C2")
APP_VERSION = "1.0.0"
PANEL = "#121E2F"
FOREGROUND = "#E8F0FB"
MUTED = "#A9B9CE"
GRID = "#2C3B50"
POSITIVE, NEGATIVE = COLORS[2], "#F7A18E"
SNR_CHANGE = "SNR change (dB)"
BENCHMARK_COLORS = (MUTED, COLORS[2], "#BDADFF", COLORS[1])
MODES = ("Original", "Noisy", *METHODS)
STYLES = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")

get_header = st.cache_data(ttl=3600, show_spinner=False)(read_header)
get_segment = st.cache_data(ttl=3600, max_entries=24, show_spinner=False)(load_segment)


def brand_header():
    st.html(f"""
        <style>{STYLES}</style>
        <header class="cs-hero">
            <div class="cs-brand">
                <span class="cs-logo" aria-hidden="true"><span class="cs-pulse"></span></span>
                <div>
                    <h1>CardioSignal</h1>
                    <p class="cs-subtitle">Biomedical Signal Processing Laboratory</p>
                </div>
            </div>
            <p class="cs-description">Add electrical interference to a real ECG recording and
                see how three digital filters affect waveform fidelity and heartbeat detection.</p>
            <p class="cs-disclaimer">Educational engineering application.
                Not intended for medical diagnosis.</p>
        </header>
    """)
    with st.expander("Getting started"):
        st.markdown(
            "1. Choose a MIT-BIH recording and lead in the sidebar.\n"
            "2. Increase the 60 Hz interference slider while keeping the other settings fixed.\n"
            "3. Select a filter, then compare the waveforms, the 60 Hz peak in the spectrum, "
            "and the heartbeat scores. Download the experiment to save your settings and results."
        )


def style_chart(figure, height, bottom=68):
    figure.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(color=FOREGROUND, family="system-ui, sans-serif", size=13),
        margin=dict(l=22, r=28, t=38, b=bottom),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        hoverlabel=dict(bgcolor="#1B3046", font_color=FOREGROUND),
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=MUTED, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=MUTED, automargin=True)
    return figure


def waveform_chart(time, traces, peaks, reference, unit, selected):
    names = ("Original", "Noisy", selected)
    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, subplot_titles=names, vertical_spacing=0.08,
    )
    for row, (name, color) in enumerate(zip(names, COLORS), 1):
        values = traces[name]
        figure.add_trace(
            go.Scattergl(x=time, y=values, mode="lines", name=name, line=dict(color=color),
                         showlegend=False, hovertemplate="%{x:.3f} s · %{y:.3f}<extra></extra>"),
            row=row, col=1,
        )
        indices = peaks[name]
        figure.add_trace(
            go.Scattergl(x=time[indices], y=values[indices], mode="markers",
                         name="Detected R peak", legendgroup="detected", showlegend=row == 1,
                         marker=dict(symbol="circle-open", color="#F9A9D5", size=9),
                         hovertemplate="Detected · %{x:.3f} s<extra></extra>"),
            row=row, col=1,
        )
        if row == 1:
            figure.add_trace(
                go.Scattergl(x=time[reference], y=values[reference], mode="markers",
                             name="MIT-BIH annotation",
                             marker=dict(symbol="x", color=FOREGROUND, size=8),
                             hovertemplate="Annotated · %{x:.3f} s<extra></extra>"),
                row=1, col=1,
            )
        figure.update_yaxes(title_text=unit, row=row, col=1)
    figure.update_xaxes(title_text="Time in recording (s)", row=3, col=1)
    style_chart(figure, 590, bottom=100)
    figure.update_layout(legend=dict(y=-0.14, yanchor="top"), hovermode="closest")
    return figure


def spectrum_chart(traces, fs, unit, selected):
    figure = go.Figure()
    for name, color in zip(("Original", "Noisy", selected), COLORS):
        frequency, amplitude = amplitude_spectrum(traces[name], fs)
        figure.add_scatter(x=frequency, y=amplitude, mode="lines", name=name,
                           line=dict(color=color),
                           hovertemplate="%{x:.2f} Hz · %{y:.4f}<extra>%{fullData.name}</extra>")
    figure.add_vline(x=MAINS_HZ, line_dash="dash", line_color=MUTED,
                     annotation_text="60 Hz")
    style_chart(figure, 385)
    figure.update_layout(xaxis_title="Frequency (Hz)", yaxis_title=f"Amplitude ({unit})")
    return figure


def compare_snr(metrics):
    comparison = metrics.copy()
    baseline = comparison.loc[comparison["Signal"] == "Noisy", "SNR (dB)"].iloc[0]
    with np.errstate(invalid="ignore"):
        comparison[SNR_CHANGE] = np.subtract(comparison["SNR (dB)"].to_numpy(), baseline)
    comparison.loc[~comparison["Signal"].isin(METHODS), SNR_CHANGE] = np.nan
    return comparison


def snr_change_chart(comparison):
    filters = comparison.loc[comparison["Signal"].isin(METHODS)]
    values = filters[SNR_CHANGE].to_numpy()
    finite = np.isfinite(values)
    figure = go.Figure(go.Bar(
        x=np.where(finite, values, np.nan), y=filters["Signal"], orientation="h",
        marker_color=[POSITIVE if value > 0 else NEGATIVE if value < 0 else MUTED
                      for value in values],
        hovertemplate="%{y}<br>%{x:+.2f} dB<extra></extra>",
    ))
    for name, value in zip(filters["Signal"], values):
        if not np.isfinite(value):
            figure.add_annotation(
                x=0, y=name, text=format_metric(value, " dB", signed=True),
                showarrow=False, xshift=8, xanchor="left", font_color=MUTED,
            )
    figure.update_xaxes(title_text="SNR change vs. noisy input (dB)", zerolinewidth=2)
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(METHODS)), showgrid=False)
    return style_chart(figure, 285)


def heartbeat_chart(metrics):
    figure = go.Figure()
    for score, color in zip(("Precision", "Recall", "F1"), COLORS):
        figure.add_bar(
            x=metrics["Signal"], y=metrics[score], name=score, marker_color=color,
            hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>",
        )
    figure.update_yaxes(title_text="Score", range=[0, 1.05], tickvals=[0, 0.25, 0.5, 0.75, 1])
    figure.update_xaxes(showgrid=False)
    figure.update_layout(barmode="group", bargap=0.30)
    return style_chart(figure, 350)


def benchmark_chart(summary, metric, *, profile):
    """Show measured trial means for one noise type."""
    figure = go.Figure()
    for method, color in zip(TREATMENTS, BENCHMARK_COLORS):
        rows = summary[summary["filter"] == method].set_index("intensity")
        levels = [level for level in INTENSITIES if level in rows.index]
        values = rows.loc[levels, f"{metric}_mean"]
        counts = rows.loc[levels, f"{metric}_count"]
        hover = "%{fullData.name}<br>%{y:.4f}<br>%{customdata} trials<extra></extra>"
        if profile:
            figure.add_scatter(
                x=levels, y=values, customdata=counts, mode="lines+markers", name=method,
                line=dict(color=color, dash="dash" if method == "Unfiltered" else "solid"),
                marker=dict(size=8), hovertemplate=hover,
            )
        else:
            figure.add_bar(x=[method], y=values, customdata=counts, name=method,
                           marker_color=color, hovertemplate=hover)
    if metric in ("precision", "recall", "f1"):
        figure.update_yaxes(range=[0, 1.03])
    figure.update_yaxes(title_text=OUTCOMES[metric])
    figure.update_xaxes(title_text="Noise intensity" if profile else None, showgrid=False)
    return style_chart(figure, 345)


@st.cache_data(show_spinner=False)
def read_benchmark_results():
    return pd.read_csv(RESULTS_DIR / DETAIL_FILE, dtype={"record": str}), pd.read_csv(RESULTS_DIR / SUMMARY_FILE)


def show_benchmark_results():
    st.subheader("Systematic filter benchmark")
    try:
        trials, summary = read_benchmark_results()
    except FileNotFoundError:
        st.info("The benchmark CSVs are missing. Run experiments.py to regenerate them.")
        return
    windows = trials[["record", "start_s"]].drop_duplicates()
    inputs = len(trials[trials["filter"] == "Unfiltered"])
    st.write(
        f"This benchmark evaluated {inputs} noisy inputs from {len(windows)} non-overlapping ECG "
        f"windows across {windows['record'].nunique()} records. Each input was scored with and without "
        "filtering. These measured results are independent of the live experiment settings."
    )
    noise = st.selectbox("Benchmark noise type", NOISE_TYPES, key="benchmark-noise")
    control, outcome = st.columns(2)
    level = control.selectbox("Intensity for filter comparison", tuple(INTENSITIES), index=1)
    metric = outcome.selectbox("Outcome", tuple(OUTCOMES), format_func=OUTCOMES.__getitem__)
    mains, gaussian, drift = INTENSITIES[level]
    active_noise = {
        NOISE_TYPES[0]: f"60 Hz sine · {mains:g} mV peak",
        NOISE_TYPES[1]: f"Gaussian noise · {gaussian:g} mV standard deviation",
        NOISE_TYPES[2]: f"0.33 Hz drift · {drift:g} mV peak",
        NOISE_TYPES[3]: f"60 Hz · {mains:g} mV peak, Gaussian · {gaussian:g} mV standard deviation, "
                        f"drift · {drift:g} mV peak",
    }
    st.caption(f"{level} setting · {active_noise[noise]}")
    by_noise = summary[summary["noise_type"] == noise]
    by_level = by_noise[by_noise["intensity"] == level]
    st.subheader("Filter performance at the selected intensity")
    st.plotly_chart(benchmark_chart(by_level, metric, profile=False), theme=None,
                    config={"displaylogo": False}, key="benchmark-filters")
    st.caption("Bars show the mean across windows and any seed repeats. Higher SNR improvement and "
               "beat scores are better. Lower RMSE and heart rate error are better.")
    st.subheader("Performance as noise increases")
    st.plotly_chart(benchmark_chart(by_noise, metric, profile=True), theme=None,
                    config={"displaylogo": False}, key="benchmark-profile")
    st.caption("Compare each line with the unfiltered input at the same intensity. A filter that "
               "helps under heavy interference can change the waveform more than it helps when noise is mild.")

    best = by_level.loc[by_level["snr_improvement_db_mean"].idxmax()]
    st.write(
        f"At **{level.lower()} {noise.lower()}**, the highest mean waveform SNR change was "
        f"**{best['snr_improvement_db_mean']:+.2f} dB** ({best['filter']}). "
        "A filter can preserve heartbeat timing even when it changes the waveform."
    )
    mean_columns = {f"{metric}_mean": label for metric, label in OUTCOMES.items()}
    overview = by_noise.rename(columns={"intensity": "Intensity", "filter": "Filter",
                                        "trials": "Trials", **mean_columns})
    st.dataframe(
        overview[["Intensity", "Filter", "Trials", *mean_columns.values()]], hide_index=True,
        column_config={label: st.column_config.NumberColumn(format="%.4f")
                       for label in mean_columns.values()},
    )

    with st.expander("Why the band-pass can lower SNR"):
        bandpass = trials[trials["filter"] == METHODS[1]]
        negative = bandpass[bandpass["snr_improvement_db"] < 0]
        controls = bandpass.drop_duplicates(["record", "start_s"])
        low = controls["clean_filter_error_below_0_5hz_mv2"]
        mid = controls["clean_filter_error_0_5_to_40hz_mv2"]
        high = controls["clean_filter_error_above_40hz_mv2"]
        fraction = (low / (low + mid + high)).median()
        improved_in_band = (negative["error_0_5_to_40hz_mv2"] <
                            negative["input_error_0_5_to_40hz_mv2"]).sum()
        st.write(
            f"The band-pass lowered full-waveform SNR in {len(negative)} of {len(bandpass)} trials. "
            f"When applied to the original windows with no added noise, a median {fraction:.1%} of the "
            f"change energy was below 0.5 Hz, including baseline offsets. The median error within "
            f"0.5–40 Hz was {np.sqrt(mid).median():.3f} mV RMS, so changes extended into that range too. "
            f"In {improved_in_band} trials with lower full-waveform SNR, error within 0.5–40 Hz actually fell."
        )
        st.caption("This frequency split cannot tell whether a removed component was an artifact or genuine ECG content. "
                   "The original recording already contains its own baseline and noise.")
    st.caption("Scope: three MLII recordings, fixed filter settings, simulated interference, and a single "
               "heartbeat detector. The results describe these windows and are for engineering education.")
    files = st.columns(2)
    files[0].download_button("Download all trial results", (RESULTS_DIR / DETAIL_FILE).read_bytes(),
                             DETAIL_FILE, "text/csv", key="benchmark-trials-download")
    files[1].download_button("Download summary statistics", (RESULTS_DIR / SUMMARY_FILE).read_bytes(),
                             SUMMARY_FILE, "text/csv", key="benchmark-summary-download")
    st.caption(f"Benchmark source · [MIT-BIH Arrhythmia Database]({DATASET_URL}) · "
               f"[ODC Attribution License 1.0]({LICENSE_URL})")


def export_experiment(metadata, metrics, time, traces, peaks, reference, score_mask):
    waveforms = pd.DataFrame({"Time (s)": time, "Included in metrics": score_mask, **traces})
    waveforms["Reference beat"] = np.isin(np.arange(len(time)), reference)
    for name, indices in peaks.items():
        waveforms[f"Detected beat | {name}"] = np.isin(np.arange(len(time)), indices)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr("settings.json", json.dumps(metadata, indent=2))
        output.writestr("metrics.csv", metrics.to_csv(index=False))
        output.writestr("waveforms.csv", waveforms.to_csv(index=False))
        output.writestr("DATA_NOTICE.txt", DATA_NOTICE)
    return archive.getvalue()


def format_metric(value, unit="", *, signed=False):
    if np.isnan(value):
        return "—"
    if np.isinf(value):
        sign = "−" if value < 0 else "+" if signed else ""
        return f"{sign}∞{unit}"
    return f"{value:+.2f}{unit}" if signed else f"{value:.2f}{unit}"


def main():
    st.set_page_config(page_title="CardioSignal · Biomedical Signal Processing Laboratory",
                       page_icon="📈", layout="wide")
    brand_header()

    with st.sidebar:
        st.header("Experiment settings")
        st.caption("Adjust a setting to rerun the experiment.")
        st.subheader("Recording")
        record = st.selectbox("MIT-BIH record", RECORDS)
        try:
            header = get_header(record)
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not read record {record}. Check the local data files or access to PhysioNet.")
            st.caption(str(error))
            return
        lead = st.selectbox("ECG lead", range(header.n_signals), format_func=lambda index: header.signals[index].name)
        fs = float(header.fs)
        unit = header.signals[lead].units
        duration = st.slider("Window length (s)", 5, 30, 10)
        max_start = int((header.n_frames - round(duration * fs)) // fs)
        start = st.number_input("Start time (s)", min_value=0, max_value=max_start, value=0, step=1)

        st.divider()
        st.subheader("Added noise")
        mains = st.slider(f"60 Hz interference amplitude ({unit})", 0.0, 1.0, 0.20, 0.01)
        gaussian = st.slider(f"Gaussian noise standard deviation ({unit})", 0.0, 0.5, 0.04, 0.01)
        drift = st.slider(f"Baseline drift amplitude ({unit})", 0.0, 1.0, 0.15, 0.01)
        seed = st.number_input("Random seed", min_value=0, max_value=2**32 - 1, value=42, step=1,
                               help="Repeat the same segment and seed to reproduce the Gaussian noise.")

        st.divider()
        st.subheader("Digital filters")
        selected = st.selectbox("Filter shown in charts", METHODS)
        with st.expander("Filter parameters"):
            st.caption(f"Notch center {MAINS_HZ:g} Hz · Q {NOTCH_Q:g}")
            low = st.slider("Band-pass lower cutoff (Hz)", 0.1, 10.0, 0.5, 0.1)
            high = st.slider("Band-pass upper cutoff (Hz)", 15.0, 100.0, 40.0, 1.0)
            order = st.slider("Butterworth prototype order", 1, 6, 3)
            window_ms = st.slider("Moving-average window (ms)", 5, 151, 25)
            st.caption(f"Effective centered window · {moving_window_samples(fs, window_ms)} samples")

    settings = FilterSettings(low, high, order, window_ms)
    first = round(start * fs)
    try:
        with st.spinner(f"Reading MIT-BIH record {record}…"):
            segment = get_segment(record, lead, first, first + round(duration * fs))
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not load the signal and annotations for record {record}.")
        st.caption(str(error))
        return
    original = segment.samples
    if not np.all(np.isfinite(original)):
        st.error("This window contains missing or invalid samples. Choose a different window.")
        return
    noisy = inject_noise(original, fs, mains, gaussian, drift, int(seed))
    traces = {"Original": original, "Noisy": noisy}
    traces.update({method: apply_filter(noisy, fs, method, settings) for method in METHODS})
    indices = np.arange(len(original))
    time = (indices + segment.start_sample) / fs
    edge = round(EDGE_SECONDS * fs)
    mask = (indices >= edge) & (indices < len(original) - edge)
    reference = segment.beats
    scored_reference = reference[mask[reference]]
    peaks = {name: detect_r_peaks(values, fs) for name, values in traces.items()}
    rows = []
    for name in MODES:
        scored_peaks = peaks[name][mask[peaks[name]]]
        rows.append({
            "Signal": name, **quality_metrics(original[mask], traces[name][mask]),
            "Heart rate (bpm)": heart_rate(scored_peaks, fs),
            **score_beats(scored_reference, scored_peaks, fs),
        })
    metrics = pd.DataFrame(rows)
    comparison = compare_snr(metrics)
    display_row = comparison.set_index("Signal").loc[selected]
    improvement = display_row[SNR_CHANGE]

    st.caption(f"MIT-BIH {record}  ·  {segment.lead}  ·  {fs:g} samples/s  ·  "
               f"{start}–{start + duration} s  ·  amplitudes in {segment.unit}")
    st.subheader(f"Experiment overview · {selected}")
    cards = st.columns(5, gap="small")
    cards[0].metric("Detected heart rate", format_metric(display_row["Heart rate (bpm)"], " bpm"), border=True)
    cards[1].metric("Input SNR", format_metric(rows[1]["SNR (dB)"], " dB"), border=True)
    cards[2].metric("Filtered SNR", format_metric(display_row["SNR (dB)"], " dB"), border=True)
    direction = "positive" if improvement > 0 else "negative" if improvement < 0 else "neutral"
    with cards[3].container(key=f"snr-{direction}"):
        st.metric("SNR improvement", format_metric(improvement, " dB", signed=True), border=True,
                  help="Filtered SNR minus input SNR. Positive values indicate closer waveform agreement.")
    cards[4].metric("Heartbeat F1", format_metric(display_row["F1"]), border=True)

    wave_tab, spectrum_tab, comparison_tab, benchmark_tab = st.tabs(
        ["Waveforms", "Frequency spectrum", "Filter comparison", "Experimental Results"]
    )
    with wave_tab:
        st.subheader("ECG waveforms")
        st.plotly_chart(waveform_chart(time, traces, peaks, reference, unit, selected),
                        theme=None, config={"displaylogo": False}, key="waveform")
        st.caption("Compare the blue original, amber noisy input, and teal filtered trace. "
                   "Zoom in to see whether filtering changes beat shape. "
                   "Circles mark detections, and crosses on the original mark annotated beats.")
    with spectrum_tab:
        st.subheader("Frequency spectrum")
        st.plotly_chart(spectrum_chart(traces, fs, unit, selected),
                        theme=None, config={"displaylogo": False}, key="spectrum")
        st.caption("A smaller filtered peak at the dashed 60 Hz line indicates less mains interference. "
                   f"FFT bin spacing is {fs / len(original):.3f} Hz.")
    with comparison_tab:
        st.subheader("SNR improvement by filter")
        st.plotly_chart(snr_change_chart(comparison), theme=None,
                        config={"displaylogo": False}, key="snr-comparison")
        st.caption("Teal bars to the right of zero mean closer agreement with the original recording. "
                   "Coral bars to the left mean greater error. A filter can remove interference and "
                   "still lower SNR by changing beat shape or removing baseline components in the reference. "
                   "Infinite or undefined changes are shown as labels.")
        st.subheader("Heartbeat detection performance")
        st.plotly_chart(heartbeat_chart(metrics), theme=None,
                        config={"displaylogo": False}, key="heartbeat-comparison")
        st.caption("Precision measures how many detections match a reference beat. Recall measures how "
                   "many reference beats were found. F1 balances them. Higher scores are better, and "
                   "undefined scores appear as gaps.")
        st.subheader("Numerical results")
        columns = {"RMSE": f"RMSE ({unit})"}
        readable = comparison.rename(columns=columns)
        order = list(readable.columns)
        order.remove(SNR_CHANGE)
        order.insert(2, SNR_CHANGE)
        decimals = ["SNR (dB)", f"RMSE ({unit})", "Heart rate (bpm)", "Precision", "Recall", "F1"]
        styled = readable.style.map(
            lambda value: f"color: {POSITIVE}" if value > 0 else f"color: {NEGATIVE}" if value < 0 else "",
            subset=[SNR_CHANGE],
        )
        st.dataframe(
            styled, hide_index=True, column_order=order,
            column_config={
                **{name: st.column_config.NumberColumn(format="%.3f") for name in decimals},
                SNR_CHANGE: st.column_config.NumberColumn(format="%+.3f"),
            },
        )
        st.caption(f"Lower RMSE means less waveform error in {unit}. All filters receive the same noisy input. "
                   "Scores use the interior window "
                   f"({EDGE_SECONDS:g} s trimmed at each end), with {len(scored_reference)} annotated beats. "
                   f"The matching tolerance is ±{MATCH_SECONDS * 1000:g} ms. "
                   "An em dash on a metric card means the value is undefined.")

    with benchmark_tab:
        show_benchmark_results()

    metadata = {
        "app_version": APP_VERSION,
        "dataset": DATASET, "dataset_url": DATASET_URL, "dataset_doi": "10.13026/C2F305",
        "dataset_license": "ODC-By 1.0",
        "dataset_license_url": LICENSE_URL,
        "record": record, "lead_index": lead, "lead": segment.lead, "units": unit,
        "sampling_rate_hz": fs, "start_sample": first, "sample_count": len(original),
        "mains_amplitude": mains, "mains_hz": MAINS_HZ, "gaussian_std": gaussian,
        "drift_amplitude": drift, "drift_hz": DRIFT_HZ, "seed": seed,
        "displayed_filter": selected, "filter_settings": asdict(settings), "notch_q": NOTCH_Q,
        "edge_trim_seconds": EDGE_SECONDS, "beat_tolerance_seconds": MATCH_SECONDS,
    }
    st.download_button(
        "Download experiment (ZIP)",
        export_experiment(metadata, metrics, time, traces, peaks, reference, mask),
        f"cardiosignal-{record}-{segment.lead}-{start}s.zip", "application/zip",
        help="Includes settings.json, metrics.csv, waveforms.csv, and data attribution.",
    )

    with st.expander("How to read the experiment"):
        st.markdown(
            "**Waveforms and spectrum.** The waveform shows voltage over time. The spectrum "
            "shows how strongly different frequencies are represented. Look near 60 Hz to see "
            "whether a filter reduces power-line interference.\n\n"
            "**Waveform quality.** Higher SNR and lower RMSE mean closer agreement with the "
            "original recording. SNR expresses the ratio in decibels. RMSE expresses the "
            f"typical error in {unit}. A perfect reconstruction gives infinite SNR.\n\n"
            "**Heartbeat detection.** Precision is the fraction of detections matched to annotations. "
            "Recall is the fraction of annotations detected. F1 combines both. Heart rate uses "
            "the median time between detected beats, and needs at least two detections."
        )
    with st.expander("About and limitations"):
        st.caption(f"CardioSignal v{APP_VERSION}")
        st.markdown(
            "The original recording is the reference for this experiment and can already contain "
            "noise. The simulated noise models a few common interference patterns. Filtering can "
            "change real ECG features, and waveform agreement and beat detection can favor different "
            "filters. The detector uses a fixed analysis band and is sensitive to lead choice, noise, "
            "and beat shape. Centered and forward–backward filters use future samples.\n\n"
            "Data from Moody and Mark, **MIT-BIH Arrhythmia Database v1.0.0**, via PhysioNet "
            "under the ODC Attribution License 1.0. The README includes the full citations and methods. "
            f"[PhysioNet dataset]({DATASET_URL}) · [Data license]({LICENSE_URL})"
        )


if __name__ == "__main__":
    main()
