
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

# تنظیمات
FS = 128
WINDOW_SECONDS = 4
WINDOW_SIZE = FS * WINDOW_SECONDS
STEP_SIZE = WINDOW_SIZE
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}
CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]

PROJECT_DIR = Path.home() / "Documents" / "EEG_Project"
DATA_DIR = Path.home() / "Documents" / "STEW"

# پیدا کردن پوشه‌ای که فایل‌های EEG در آن هستند
sample_files = list(DATA_DIR.rglob("sub01_lo.txt"))

if not sample_files:
    raise FileNotFoundError(
        "فایل sub01_lo.txt پیدا نشد. مسیر پوشه STEW را بررسی کن."
    )

DATASET_DIR = sample_files[0].parent
print(f"Dataset folder: {DATASET_DIR}")

# فیلتر میان‌گذر 1 تا 40 هرتز
sos = butter(
    4,
    [1, 40],
    btype="bandpass",
    fs=FS,
    output="sos",
)

rows = []
missing_files = []

for subject in range(1, 49):
    for condition in ("lo", "hi"):
        filename = f"sub{subject:02d}_{condition}.txt"
        filepath = DATASET_DIR / filename

        if not filepath.exists():
            missing_files.append(filename)
            continue

        signal_data = pd.read_csv(
            filepath, sep=r"\s+", header=None
        ).to_numpy(dtype=float)

        if signal_data.shape[1] != len(CHANNELS):
            raise ValueError(
                f"{filename}: expected 14 channels, "
                f"found {signal_data.shape[1]}"
            )

        if not np.isfinite(signal_data).all():
            raise ValueError(f"Non-finite values in {filename}")

        # حذف میانگین هر کانال و فیلتر کردن کل سیگنال پیوسته
        signal_data = signal_data - signal_data.mean(axis=0)
        filtered = sosfiltfilt(sos, signal_data, axis=0)

        # استخراج ویژگی‌ها از پنجره‌های 4 ثانیه‌ای
        window_number = 0

        for start in range(
            0, len(filtered) - WINDOW_SIZE + 1, STEP_SIZE
        ):
            segment = filtered[start:start + WINDOW_SIZE]
            row = {
                "subject": subject,
                "condition": condition,
                "window": window_number,
            }

            for channel_index, channel in enumerate(CHANNELS):
                frequencies, psd = welch(
                    segment[:, channel_index],
                    fs=FS,
                    nperseg=256,
                    noverlap=128,
                )

                for band_name, (low, high) in BANDS.items():
                    mask = (
                        (frequencies >= low)
                        & (frequencies < high)
                    )

                    row[f"{channel}_{band_name}"] = float(
                        np.mean(psd[mask])
                    )

            rows.append(row)
            window_number += 1

        print(
            f"Processed {filename}: "
            f"{window_number} windows"
        )

features = pd.DataFrame(rows)
output_file = PROJECT_DIR / "eeg_features_filtered.csv"
features.to_csv(output_file, index=False)

print("\nFeature extraction complete.")
print(f"Output: {output_file}")
print(f"Total windows: {len(features)}")
print(f"Number of features: {len(CHANNELS) * len(BANDS)}")

if missing_files:
    print(f"Missing recordings: {len(missing_files)}")
    print(missing_files)

print("\nPreview:")
print(features.head())

