# CardioSignal learning guide

## Read the original recording

Start with record 100 and the first lead. Set the three noise sliders to zero. An ECG plots measured voltage over time. Zoom into a few beats and look for the sharp part of each beat, called the QRS complex. Circles are detector estimates. Crosses are times marked in the database. At 360 samples/s, adjacent samples are about 2.78 ms apart.

## Isolate one kind of noise

Set 60 Hz interference to 0.20 mV and leave Gaussian noise and drift at zero. View the frequency spectrum and look at the dashed 60 Hz line. Compare the notch with the other filters. Increase just the interference amplitude and download each run. Use the noisy and filtered SNR values to calculate the SNR change in dB. Inspect the waveform around a beat before interpreting a higher SNR as a better result.

## Compare smoothing with frequency selection

Return the 60 Hz amplitude to zero, then add Gaussian noise and drift one at a time. A moving average replaces each sample with a neighborhood mean. A longer window can reduce rapid variation and also flatten sharp peaks. A band-pass filter lets a chosen range of frequencies through and can remove the slow drift. Try changing one filter parameter at a time.

## Measure heartbeat detection

Read the true positive, false positive, and false negative counts in the comparison table. A high precision means most marked detections correspond to reference beats. A high recall means most reference beats were found. Two filters can have similar F1 and different waveform RMSE. Look at the waveforms and counts together to explain the difference.

## Check whether a result repeats

Fix the seed while comparing filters or amplitudes so Gaussian differences come from the setting you changed. Then try several seeds, another lead, and other records. Save ZIP files to `results/`. Record the settings you changed, the metrics you observed, and what the waveforms suggest. Treat each conclusion as evidence from the windows tested.

## Follow the Python code

Start with `app.py` to see how sidebar values are passed into functions. In `ecg_data.py`, follow a selected record from files to a NumPy array with physical units. In `signal_processing.py`, read `inject_noise` first, then `apply_filter` and `quality_metrics`. Run the tests and compare each assertion with the corresponding equation or filter behavior.
