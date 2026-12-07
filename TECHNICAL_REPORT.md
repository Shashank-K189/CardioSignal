# CardioSignal systematic ECG filtering investigation

Technical report for CardioSignal v1.0.0 · December 7, 2026

## Research question

How do three fixed digital filters change waveform fidelity and heartbeat detection as the type and intensity of electrical interference vary? Waveform fidelity is measured against the original recording, which can contain baseline offsets, drift, and other existing noise.

## Experimental design

The experiment used the MLII lead from MIT-BIH Arrhythmia Database records 100, 101, and 103. Six non-overlapping 20-second windows per record started at 0, 300, 600, 900, 1,200, and 1,500 seconds. WFDB loaded the physical waveform in mV at 360 samples/s and the beat annotations. The same 0.5 seconds were excluded at each end for waveform, detection, and heart rate scoring.

| Intensity | 60 Hz sinusoid peak (mV) | Gaussian standard deviation (mV) | 0.33 Hz drift peak (mV) |
|---|---:|---:|---:|
| Low | 0.05 | 0.02 | 0.05 |
| Medium | 0.20 | 0.08 | 0.20 |
| High | 0.50 | 0.20 | 0.50 |

Each single-noise condition sets the other two amplitudes to zero. Combined noise uses all three at the same intensity level. Both sines start at zero phase. Gaussian and combined noise use two replicates, with root seeds 42 and 314159. NumPy derives the per-window seed from the root seed, record number, and start second. For that window and root seed, the Gaussian draw is shared across the Gaussian-only and combined conditions and scaled across intensities. Deterministic sine-only cases ran once per window.

The matrix contains **12 noise type × intensity settings** and **216 window × setting combinations** before stochastic replication. It yielded **324 noisy inputs**, evaluated unfiltered and with each of three filters for **1,296 evaluations** and **48 noise type × intensity × treatment summary groups**. Each treatment received exactly the same samples within a trial.

| Treatment | Fixed parameters |
|---|---|
| Unfiltered | No experimental filter. The common heartbeat detector still uses its internal analysis filter. |
| Notch | 60 Hz center, Q = 30, forward–backward. |
| Butterworth band-pass | 0.5–40 Hz single-pass design cutoffs, prototype order 3, second-order sections, forward–backward. |
| Moving average | Centered 9 samples (25 ms), with reflection at the ends. |

## Measures and validation

SNR uses the original window variance divided by mean squared error, expressed in dB. For positive finite powers the difference in output and input SNR equals 10 log₁₀(input MSE / output MSE). RMSE is the square root of error power in mV. This makes SNR gain and RMSE linked within each trial. Averaging the dB gains and averaging the RMSE values can rank close treatments differently.

The unchanged detector was applied to every treatment. A sorted one-to-one match within ±100 ms determines precision, recall, and F1. Both annotated and detected heart rates are estimated from the median interior interbeat interval. The signed error is detected minus annotated heart rate, and the absolute error is its magnitude. Summary statistics describe trial-level distributions, while TP, FP, and FN columns pool counts across trials. Repeated trials share recordings, so the pooled counts are not independent observations.

To investigate the band-pass, every filter was also applied to each original window with no added noise. For reference **x**, noisy input **y**, and filter **F**, the total error **F(y) − x** was split as **[F(x) − x] + [F(y) − F(x)]**. The first term measures the filter’s change to the existing recording. The second measures remaining injected noise under these linear filters. Their powers add only after including twice the mean cross-product. Separately, a Parseval-normalized FFT partitions error power into below 0.5 Hz (including DC), 0.5–40 Hz, and above 40 Hz. The rectangular scored window gives an exact power partition over discrete bins, with spectral leakage near boundaries. The exported values reconciled with time-domain MSE to within 2 × 10⁻¹⁶ mV² for both checks.

## Measured results

Best mean SNR change versus the noisy input. Unfiltered is the 0 dB comparison.

| Noise | Low | Medium | High |
|---|---|---|---|
| 60 Hz interference | Notch +14.42 dB | Notch +26.46 dB | Notch +34.40 dB |
| Gaussian noise | Unfiltered 0.00 dB | Moving average +1.26 dB | Moving average +6.67 dB |
| Baseline drift | Unfiltered 0.00 dB | Unfiltered 0.00 dB | Band-pass +2.04 dB |
| Combined noise | Notch +2.32 dB | Moving average +2.49 dB | Band-pass +5.18 dB |

The notch targets mains interference and preserved the rest of the waveform well in the pure 60 Hz trials. The moving average reduced stronger broadband Gaussian noise, although at low intensity its smoothing introduced more error than the noise. The band-pass performed best on high drift and high combined noise, where removing the injected interference outweighed its changes to the reference. The medium combined result was close: moving average +2.49 dB and notch +2.43 dB. That 0.06 dB gap is descriptive and does not establish a reliable advantage across other recordings.

Mean F1 ranged from 0.9994 to 1.000 across summary groups, and mean absolute heart-rate error stayed below 0.067 bpm in every group. Across repeated evaluations the detector produced 16 unmatched detections and no unmatched reference beats. All trials had defined precision, recall, F1, and heart rate error. The detector already applies an internal 5–20 Hz band-pass. Its stability here shows that waveform improvements seldom changed annotation matching under this test, with these records and the chosen tolerance.

### Why the band-pass sometimes lowered SNR

The band-pass had negative SNR improvement in **250 of 324** trials. On the 18 no-added-noise controls, a median **99.1%** of its error power was below 0.5 Hz, with a median absolute mean shift of **0.283 mV**. The original waveform therefore carried a baseline that the filter removed and the raw RMSE still counted as error. The median control error within **0.5–40 Hz was 0.0195 mV RMS**, so baseline removal did not explain every change. The filter also attenuates frequency components within and above the boundaries of its usable band. In **63** of the 250 trials with worse whole-waveform SNR, the error within 0.5–40 Hz still decreased relative to the noisy input.

The spectral breakdown provides evidence of baseline removal and passband changes. It cannot identify every low-frequency component as artifact or every in-band change as unwanted distortion. A separate clean reference or a morphology-specific comparison would be needed to make those judgments.

## Limitations

- Three MLII recordings and six fixed windows per record provide a small, nonrandom sample. Noise types and seeds reuse the same reference windows. The reported means and spreads are descriptive.
- Fixed-frequency sinusoids and white Gaussian noise do not represent motion artifacts, clipping, changing mains frequencies, all electrode noise, or the full range of ECG signals.
- Filter parameters were held fixed. Other parameters could change the rankings. Forward–backward and centered filters are offline methods. Trimming reduces edge effects and may leave some transients.
- The detector’s internal filter, the ±100 ms tolerance, short windows, and abundant detectable beats limit what the near-ceiling scores say about harder conditions or exact timing. Rate estimates based on median beat intervals can remain stable despite individual detection errors.
- The original ECG is a practical reference for controlled injection. These measurements are unsuitable for medical diagnosis or conclusions about clinical accuracy.

## Reproduction and artifacts

From the project root, run `.\.venv\Scripts\python.exe experiments.py`. This writes [trial results](results/systematic_trials.csv) and [summary statistics](results/systematic_summary.csv). View both comparison and intensity-response graphs in the app’s **Experimental Results** tab.

Data are from Moody and Mark, *MIT-BIH Arrhythmia Database*, v1.0.0, via PhysioNet under ODC Attribution License v1.0. The [README](README.md) lists the full citations. [Dataset](https://doi.org/10.13026/C2F305) · [Data license](https://physionet.org/content/mitdb/view-license/1.0.0/)
