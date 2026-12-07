# Experiment results

Save downloaded experiment ZIP files or their extracted contents here. These live experiment exports stay local. Each ZIP contains the settings, per-filter scores, and sample-level waveforms and heartbeat markers.

- [systematic_trials.csv](systematic_trials.csv) contains one row per input and treatment, with the measurement settings and scores. Columns ending in `_mv2` are mean squared amplitudes in mV². Blank seeds identify deterministic conditions.
- [systematic_summary.csv](systematic_summary.csv) contains trial counts plus valid counts, mean, sample standard deviation, median, minimum, and maximum for each metric, grouped by noise type, intensity, and treatment. TP, FP, and FN are summed.
- `systematic_figures.html`, when present locally, is an offline interactive figure export. The Streamlit tab provides configurable versions of the same charts.

The two canonical CSVs are included with the source for Community Cloud. They contain information from the MIT-BIH Arrhythmia Database v1.0.0 and carry its source and license URLs. See the [technical report](../TECHNICAL_REPORT.md) for methods. [Dataset](https://physionet.org/content/mitdb/1.0.0/) · [ODC Attribution License v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/)
