import logging
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

import sys
from pathlib import Path

# Ensure src is on Python path regardless of where code is run from
SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from helpers.config import *

from mojito.download import download_brick
from mojito.writer import combine_bricks

from MojitoProcessor.process.sigprocess import process_pipeline
from MojitoProcessor.io.read import (
    load_file,
    load_processed,
    report_info_from_loaded_file,
)
from MojitoProcessor.io.write import write

# Show pipeline progress at INFO level
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s | %(message)s",
)

DATAFILE_PATH = str(INFERENCE / 'mojito' / 'mojito-dataset.h5')
OUTPUT_PATH = str(INFERENCE / 'mojito' / 'mojito_processed.h5')

def load_data(mojito_data_file):
    load_days = None  # set to None to load the full dataset
    data = load_file(mojito_data_file, load_days=load_days)

    n_samples = len(data["tdis"]["X"])
    duration = n_samples * data["dt"]
    print(f"Loaded: {n_samples:,} samples @ {data['fs']} Hz ({duration / 86400:.2f} days)")
    print(f"TDI channels: {list(data['tdis'].keys())}")
    return data

def process_dataset(data, output_path):
    # ── Pipeline parameters ───────────────────────────────────────────────────────

    # Downsampling parameters
    downsample_kwargs = {
        "target_fs": 0.2,  # Hz — target sampling rate (None = no downsampling).
        "kaiser_window": 31.0,  # Kaiser window beta parameter (higher = more aggressive anti-aliasing)
    }

    # Filter parameters
    filter_kwargs = {
        "highpass_cutoff": 5e-6,  # Hz — high-pass cutoff (always applied)
        "lowpass_cutoff": 0.8
        * downsample_kwargs[
            "target_fs"
        ],  # Hz — low-pass cutoff (set None for high-pass only)
        "order": 2,  # Butterworth filter order
    }

    # Trim parameters
    trim_kwargs = {
        "fraction": 0.00,  # Fraction of post-downsample duration trimmed from each end.
        # Total amount of data remaining is (1 - fraction) * N, for N
        # the number of samples after downsampling.
    }

    # Segmentation parameters
    truncate_kwargs = {
        "days": 73,  # Segment length in days (splits dataset into 7-day chunks)
    }

    # Window parameters
    window_kwargs = {
        "window": "tukey",  # Window type: 'tukey', 'hann', 'hamming', 'blackman', `planck`, or None for no windowing
        "alpha": 0.0,  # Taper fraction for Tukey window
    }
    # ─────────────────────────────────────────────────────────────────────────────

    processed_segments = process_pipeline(
        data,
        downsample_kwargs=downsample_kwargs,
        filter_kwargs=filter_kwargs,
        trim_kwargs=trim_kwargs,
        truncate_kwargs=truncate_kwargs,
        window_kwargs=window_kwargs,
    )

    write(
        output_path=output_path,
        segments=processed_segments,  # write segments 0, 2, 3 — omit to write all
        raw_data=data,
        filter_kwargs=filter_kwargs,
        downsample_kwargs=downsample_kwargs,
        trim_kwargs=trim_kwargs,
        truncate_kwargs=truncate_kwargs,
        window_kwargs=window_kwargs,
        )

    print(f"Wrote segments to: {output_path}")

def main():
    data = load_data(DATAFILE_PATH)
    process_dataset(data, OUTPUT_PATH)

if __name__ == '__main__':
    main()