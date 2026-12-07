"""Read the supported MIT-BIH records and their beat annotations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

RECORDS = ("100", "101", "103")
DATASET = "mitdb/1.0.0"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_URL = "https://physionet.org/content/mitdb/1.0.0/"
LICENSE_URL = "https://physionet.org/content/mitdb/view-license/1.0.0/"
DATA_NOTICE = (
    "Contains information from the MIT-BIH Arrhythmia Database v1.0.0 "
    "(George Moody and Roger Mark, PhysioNet), made available under the "
    f"Open Data Commons Attribution License v1.0.\nDataset: {DATASET_URL}\n"
    f"License: {LICENSE_URL}\n"
)
# WFDB beat labels. Rhythm changes, comments, and artifacts are excluded.
BEAT_SYMBOLS = frozenset("N L R B A a J S V r F e j n E / f Q".split())


@dataclass(frozen=True)
class ECGSegment:
    samples: np.ndarray
    fs: float
    unit: str
    lead: str
    start_sample: int
    beats: np.ndarray


def _record_source(record):
    if record not in RECORDS:
        raise ValueError(f"Unsupported MIT-BIH record {record!r}")
    filenames = [f"{record}.{ext}" for ext in ("hea", "dat", "atr")]
    missing = [name for name in filenames if not (DATA_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundled ECG files: {', '.join(missing)}")
    return str(DATA_DIR / record)


def read_header(record):
    return wfdb.read_header(f"{_record_source(record)}.hea")


def load_segment(record, lead_index, start_sample, stop_sample):
    source = _record_source(record)
    recording = wfdb.read_record(
        f"{source}.hea", layout="uniform", start=start_sample, stop=stop_sample,
        channels=[lead_index], kind="physical",
    )
    annotations = wfdb.read_annotations(
        f"{source}.atr", start=start_sample, stop=stop_sample, relative_samples=True,
    )
    is_beat = np.isin(annotations.symbol, list(BEAT_SYMBOLS))
    channel = recording.metadata.signals[0]
    return ECGSegment(
        recording.signals.values[:, 0], float(recording.metadata.fs), channel.units,
        channel.name, start_sample, annotations.sample[is_beat],
    )
