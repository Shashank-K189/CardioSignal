# CardioSignal v1.0.0

CardioSignal is a Python engineering lab for investigating how digital filters affect ECG waveform fidelity and heartbeat detection under electrical interference. It uses real, annotated recordings and recalculates the experiment whenever a setting changes. It is educational and is not intended for medical diagnosis.

The project began as an independent engineering investigation into a practical question. When a filter makes an ECG look cleaner, does it also help a detector find its beats?

- **Waveforms** shows original, noisy, and filtered ECGs with detected peaks and reference beat annotations.
- **Frequency spectrum** shows how filtering changes the 60 Hz interference peak and other frequencies.
- **Filter comparison** compares waveform fidelity and beat detection for the live experiment.
- **Experimental Results** explores and downloads the measured benchmark across 12 noise settings.

![CardioSignal dashboard with experiment settings, signal quality cards, and four analysis tabs](docs/cardiosignal-dashboard.jpg)

## Run locally

Open PowerShell in the CardioSignal folder. Use the existing virtual environment to start a server bound to your computer.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Press Ctrl+C in PowerShell to stop the server.

On a fresh checkout, use Python 3.12 to create an environment with `python -m venv .venv` and install the pinned dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. On macOS or Linux, use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows executable in the install and launch commands. If the three files for a selected record are present in `data/`, the app uses them offline. Otherwise WFDB reads directly from versioned PhysioNet URLs. To prepare an offline copy, place each record’s `.hea`, `.dat`, and `.atr` files from the dataset page in `data/`. The folder is ignored by Git.

To run the tests, install `requirements-dev.txt` with the same pip command, then run `.\.venv\Scripts\python.exe -m pytest -q` from the project root. Tests requiring the real recordings skip if the local files are absent.

## Methods

Select record 100, 101, or 103, either recorded lead, and a 5–30 s window. WFDB converts the digital samples to physical amplitudes using calibration from the headers. All three records use 360 samples/s and mV, as read from their metadata.

| Component | Implementation |
|---|---|
| Interference | A 60 Hz sine with adjustable peak amplitude, independent zero-mean Gaussian samples with adjustable standard deviation, and a 0.33 Hz sine with adjustable peak amplitude for baseline drift. The sines restart at zero phase for each window. NumPy's seeded generator makes the Gaussian sequence repeatable. |
| Notch | A second-order 60 Hz IIR notch with Q = 30, equivalent to a 2 Hz single-pass design bandwidth. SciPy applies it forward and backward. |
| Band-pass | A Butterworth design with independently configurable lower and upper cutoffs and prototype order. The default is 0.5–40 Hz and order 3. The cutoff values describe the single-pass design. A prototype order N gives a single-pass band-pass order of 2N. |
| Moving average | A centered average over the nearest odd window length in samples, with reflected values at the ends. The 25 ms default gives nine samples at 360 Hz. |
| Spectrum | Remove the window mean, apply a periodic Hann window, and compute the real FFT. Divide by the window sum and double positive-frequency bins except Nyquist when present. The resulting one-sided amplitude is calibrated for bin-centered sinusoids, with frequency resolution equal to sampling rate divided by window size. Off-bin components spread across bins. |
| R-peak detector | Use the same detector for each trace. Its internal 5–20 Hz band-pass and 80 ms smoothed magnitude highlight QRS activity. Candidate heights and prominences scale with the envelope’s median and 95th percentile. Candidates are at least 250 ms apart before localization to the largest band-limited magnitude within ±80 ms. Both polarities are supported. |

Forward–backward filtering cancels phase delay and squares the single-pass magnitude response. The centered filters and detector use samples on both sides of each point. These algorithms operate on complete windows and can have boundary artifacts. The first and last 0.5 s are excluded from metrics and heart rate. The comparison table uses the same interior samples for every trace.

### Signal quality and beat scores

For the original recorded reference **x** and a trace **y**, both taken from the scored interior, RMSE is the square root of the mean of **(y − x)²**, in the lead’s units. SNR in dB is **10 log₁₀(var(x) / mean((y − x)²))**. Centering the reference in the numerator removes its DC contribution while the denominator still penalizes differences in baseline. A zero error gives positive infinity when reference variance is positive.

The WFDB `.atr` files provide reference beat times. The loader accepts beat labels and omits rhythm-change, artifact, and other nonbeat markers. Matching visits sorted detections and annotations in order and pairs the earliest feasible samples within **±100 ms** (36 samples at 360 Hz). Each sample is used at most once, maximizing pair count under this fixed tolerance. A matched pair counts as a true positive. Remaining detections count as false positives and remaining annotations as false negatives. Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is 2TP/(2TP+FP+FN). Zero-denominator scores are undefined. A beat close to a scoring boundary may have its corresponding event outside the interior. Estimated heart rate is 60 divided by the median detected interbeat interval in seconds, with a minimum of two detection times.

The original can already contain noise. SNR and RMSE measure agreement with that recording, including its existing artifacts and baseline. Band-pass filtering can raise RMSE by removing the reference’s baseline or changing genuine ECG components. The detector is a teaching algorithm and can miss or misplace beats under heavy noise, different leads, and unusual beat shapes. These three records and short experiments do not establish clinical accuracy.

## Reproduce and export

Keep the recording, lead, window, noise settings, seed, and filter parameters fixed. The ZIP export includes experiment settings, data attribution, metrics for all five traces, and waveforms with reference and detected beat flags and the scoring mask. Blank values in the CSV represent undefined metrics. See [the learning guide](LEARNING_GUIDE.md) for example experiments.

The **Experimental Results** tab shows the fixed benchmark across records 100, 101, and 103 independently of the live controls. Its 18 MLII windows and 12 noise settings produced 324 noisy inputs after Gaussian seed replication, with 1,296 treatment evaluations. Download the measured [trial results](results/systematic_trials.csv) or [summary statistics](results/systematic_summary.csv), and see the [technical report draft](TECHNICAL_REPORT.md) for the design, numerical noise levels, and baseline-removal analysis. Regenerate both CSVs from the project root with `.\.venv\Scripts\python.exe experiments.py`. The app reads the generated CSVs directly.

The notch improved mean SNR by **14.42–34.40 dB** under isolated 60 Hz interference. The moving average gained **6.67 dB** under high Gaussian noise, and the band-pass gained **5.18 dB** under high combined noise. Mean F1 stayed above 0.999 across the benchmark groups. Those results apply to three MLII recordings, selected windows, simulated noise, fixed filters, and one detector. They provide limited evidence about clinical ECGs and other recording conditions.

## Data attribution and license

- Moody, G., & Mark, R. (2005). *MIT-BIH Arrhythmia Database*, version 1.0.0. PhysioNet. RRID:SCR_007345. [Dataset DOI](https://doi.org/10.13026/C2F305)
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11446209/)
- Pollard, T. et al. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. [Publication DOI](https://doi.org/10.1038/s44360-026-00096-z)

This application and its exports contain information from the MIT-BIH Arrhythmia Database, available under the Open Data Commons Attribution License v1.0. Keep source and license notices with shared results. When redistributing covered database material, preserve existing notices and include the license or its URL alongside the material and documentation. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/) · [Data license](https://physionet.org/content/mitdb/view-license/1.0.0/)

The source tree excludes the downloaded recordings. The app displays the dataset notice, the live ZIP includes `DATA_NOTICE.txt`, and both benchmark CSVs carry the dataset and license URLs. The dataset and its derived results retain their attribution under the ODC Attribution License v1.0.

## Software license

The original CardioSignal software is available under the [MIT License](LICENSE). Third-party dependencies and the MIT-BIH dataset have their own license terms.

## AI-assisted development

The project owner defined the research goals and requirements and manually tested the running application. OpenAI Codex assisted with implementation, experiment execution, automated testing, documentation, and the release audit. Reported measurements came from executing the benchmark on the cited public ECG recordings.

## Community Cloud

The repository uses a root `app.py` and `requirements.txt`. When publication is approved, select `app.py` as the entry point and Python 3.12 in Community Cloud. The hosted app will need outbound access to the public PhysioNet files and requires no dataset credentials. [Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
