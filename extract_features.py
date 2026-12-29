
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch

# Locate the dataset
base_dir = Path.home() / "Documents" / "STEW"
matches = list(base_dir.rglob("sub01_lo.txt"))

if not matches:
    raise FileNotFoundError("Could not find sub01_lo.txt")

data_dir = matches[0].parent

sampling_rate = 128
window_seconds = 4
window_samples = sampling_rate * window_seconds

channels = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

bands = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}

rows = []

for subject in range(1, 49):
    for condition in ["lo", "hi"]:
        filename = f"sub{subject:02d}_{condition}.txt"
        path = data_dir / filename

        if not path.exists():
            print("Missing file:", filename)
            continue

        data = np.loadtxt(path)

        # Split into non-overlapping 4-second windows
        n_windows = len(data) // window_samples

        for window_idx in range(n_windows):
            segment = data[
                window_idx * window_samples:
                (window_idx + 1) * window_samples
            ]

            row = {
                "subject": subject,
                "condition": condition,
                "window": window_idx,
            }

            for ch_idx, ch_name in enumerate(channels):
                signal = segment[:, ch_idx]

                # Remove each segment's mean before spectral analysis
                signal = signal - np.mean(signal)

                frequencies, psd = welch(
                    signal,
                    fs=sampling_rate,
                    nperseg=window_samples
                )

                for band_name, (low, high) in bands.items():
                    mask = (frequencies >= low) & (frequencies < high)

                    # Mean power spectral density in this band
                    row[f"{ch_name}_{band_name}"] = (
                        np.mean(psd[mask]) if np.any(mask) else np.nan
                    )

            rows.append(row)

features = pd.DataFrame(rows)

output_path = (
    Path.home() / "Documents" / "EEG_Project" / "eeg_features.csv"
)

features.to_csv(output_path, index=False)

print("\nFeature extraction completed.")
print("Number of windows:", len(features))
print("Number of columns:", len(features.columns))
print("Subjects found:", features["subject"].nunique())
print("Conditions:")
print(features["condition"].value_counts())
print("Saved to:", output_path)
print("\nFirst five rows:")
print(features.head())

