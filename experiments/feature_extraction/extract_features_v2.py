from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch

project_dir = Path.home() / "Documents" / "EEG_Project"
base_dir = Path.home() / "Documents" / "STEW"

# Locate the dataset
eeg_files = list(base_dir.rglob("sub01_lo.txt"))
if not eeg_files:
    raise FileNotFoundError(
        "sub01_lo.txt was not found inside Documents/STEW"
    )

dataset_dir = eeg_files[0].parent
print("Dataset directory:", dataset_dir)

# STEW settings
fs = 128
window_seconds = 4
window_size = fs * window_seconds

channels = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

bands = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30)
}

rows = []

for subject_id in range(1, 49):
    for condition in ["lo", "hi"]:
        filename = f"sub{subject_id:02d}_{condition}.txt"
        file_path = dataset_dir / filename

        if not file_path.exists():
            print("Skipping missing file:", filename)
            continue

        signal = pd.read_csv(
            file_path, sep=r"\s+", header=None
        ).to_numpy(dtype=float)

        if signal.shape[1] != len(channels):
            print("Unexpected channel count:", filename, signal.shape)
            continue

        for window_index, start in enumerate(
            range(0, len(signal) - window_size + 1, window_size)
        ):
            segment = signal[start:start + window_size].copy()
            segment -= segment.mean(axis=0, keepdims=True)

            row = {
                "subject": subject_id,
                "condition": condition,
                "window": window_index
            }

            for channel_index, channel in enumerate(channels):
                x = segment[:, channel_index]

                frequencies, psd = welch(
                    x,
                    fs=fs,
                    nperseg=256,
                    noverlap=128,
                    detrend="constant"
                )

                for band_name, (low, high) in bands.items():
                    mask = (
                        (frequencies >= low) &
                        (frequencies < high)
                    )

                    # Integrate the power spectral density
                    power = np.trapezoid(
                        psd[mask], frequencies[mask]
                    )

                    row[f"{channel}_{band_name}"] = np.log10(
                        max(power, 1e-12)
                    )

            rows.append(row)

features = pd.DataFrame(rows)
output_path = project_dir / "eeg_features_v2.csv"
features.to_csv(output_path, index=False)

print("\nFeature extraction completed.")
print("Shape:", features.shape)
print("Participants:", features["subject"].nunique())
print("Conditions:")
print(features["condition"].value_counts())
print("Saved to:", output_path)
