# CardioSignal development log

## December 7, 2026

- Built the first runnable Streamlit version with selection of recording, lead, and segment, adjustable noise, interactive waveform and FFT plots, and three digital filters.
- Added R-peak detection, one-to-one annotation scoring, heart rate, SNR and RMSE, and a downloadable ZIP containing experiment settings, scores, and sample-level signals and markers.
- Downloaded the public MIT-BIH waveform, header, and annotation files for records 100, 101, and 103 after approval. Verified that a five-second remote WFDB read from each record matched its local samples and annotation indices.
- Corrected the dashboard test’s entry-point path after the initial run. The Windows sandbox blocked the loopback socket used by Streamlit's testing runtime. The approved local test run completed with **15 passed**. A separate localhost server startup returned HTTP 200 for both the health endpoint and the application route.
- Added pinned dependencies and documented the data license, experimental methods, local launch, and future Community Cloud configuration. No GitHub publication or public deployment was performed.

### Dashboard redesign

- Added a dark navy and slate theme, ECG pulse logo, branded header, metric cards, and a getting-started guide. Applied the same signal colors to the waveform and spectrum charts.
- Added a signed SNR improvement card, a per-filter SNR change chart, and a grouped precision, recall, and F1 chart. The comparison table now shows SNR change relative to the noisy input. Negative values remain visible, and the interface explains how filtering can change the reference waveform’s shape or baseline.
- Retained the signal-processing algorithms, controls, dataset attribution, and experiment export format. The redesign uses local CSS and adds no dependencies.
- The regression suite passed all **16 tests**, including the live dashboard and SNR edge cases. A localhost startup check returned HTTP 200 for the health and app routes.

### Systematic ECG benchmark

- Ran 18 non-overlapping MLII windows from records 100, 101, and 103 through 12 noise type and intensity settings. Two paired seeds for the Gaussian and combined settings yielded 324 noisy inputs and 1,296 evaluations across four treatments. A second run reproduced both benchmark CSVs byte for byte.
- Quantified waveform fidelity, annotation matches, and heart rate error. Split the band-pass error into frequency ranges and measured what the filter changed with no added noise. The band-pass reduced full-waveform SNR in 250 trials. A median 99.1% of its no-added-noise control error power was below 0.5 Hz.
- Added the dark **Experimental Results** tab, downloadable CSVs, an offline interactive figure export, and a technical report draft. The live experiment still uses its original algorithms.
- Updated the dashboard regression test to select recording and filter controls from the sidebar after the benchmark added its own selectors. All **21 tests passed**, including paired scoring, spectral power accounting, saved summaries, and chart data validation.

### v1.0.0 pre-release audit

- Opened all four tabs in the local browser. Verified the expected plots and captured the dashboard for the README. Reproduced both CSVs byte for byte, independently recomputed all 48 summary groups, and checked all 12 reported winners and 96 benchmark chart variants against the CSV values.
- Added dataset and license URLs to both benchmark CSVs and a separate attribution notice inside live experiment ZIPs. Documented the actual AI assistance and the project owner's requirements and manual application testing.
- Separated pytest into development requirements and pinned Jinja2 explicitly for table styling. The runtime manifest resolved to Linux x86-64 Python 3.12 wheels, the local environment passed pip's dependency check, and WFDB’s remote fallback matched local waveform samples and annotations for all three records.
- All **21 automated tests passed**. Checked the prospective public file set for credentials, private paths, raw recordings, virtual environment, and generated local artifacts. The project remains local. The hosted runtime and a Git release commit and tag remain pending.

### v1.0.1 bundled ECG recordings

- The v1.0.0 Git tree did not include ECG files, so the hosted app depended on live PhysioNet reads. The reported header load error did not recur during the initial cloud check.
- Bundled the nine original files for records 100, 101, and 103 with separate ODC Attribution 1.0 documentation. Verified every file byte for byte against PhysioNet and prevented line-ending conversion on the bundled files.
- Made the record loader local-only and added a specific error for missing bundled files. All **22 tests passed**, including waveform and reference annotation checks for every record with network connections blocked.
