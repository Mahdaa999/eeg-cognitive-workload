from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"

FS = 128
WINDOW_SIZE = 4 * FS

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

BANDS = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}

sos = butter(4, [1, 40], btype="bandpass", fs=FS, output="sos")

# Suspicious window and a comparison window.
CASES = [
    (13, 36, "F4"),
    (34, 21, "T7"),
    (1, 0, "F4"),
]

for subject, window, channel in CASES:
    path = DATA / f"sub{subject:02d}_hi.txt"
    raw = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=float)

    idx = CHANNELS.index(channel)
    start = window * WINDOW_SIZE
    segment_raw = raw[start:start + WINDOW_SIZE, idx].copy()

    # Filter the full recording before selecting the window.
    centered_full = raw - raw.mean(axis=0, keepdims=True)
    filtered_full = sosfiltfilt(sos, centered_full, axis=0)
    segment_filtered = filtered_full[start:start + WINDOW_SIZE, idx].copy()

    print("\n" + "=" * 65)
    print(f"Subject {subject}, window {window}, channel {channel}")
    print("=" * 65)

    for label, segment in [
        ("Raw", segment_raw),
        ("Filtered", segment_filtered),
    ]:
        segment = segment - segment.mean()

        freq, psd = welch(
            segment,
            fs=FS,
            nperseg=256,
            noverlap=128,
        )

        print(f"\n{label}:")
        print(f"  Signal std: {np.std(segment):.6g}")
        print(f"  Signal peak-to-peak: {np.ptp(segment):.6g}")

        for band, (low, high) in BANDS.items():
            mask = (freq >= low) & (freq < high)
            band_psd = psd[mask]
            df = freq[1] - freq[0]

            mean_psd = np.mean(band_psd)
            integrated_power = np.sum(band_psd) * df

            print(
                f"  {band}: mean PSD={mean_psd:.6g}, "
                f"band power approx={integrated_power:.6g}"
            )

print("\nDone. No source files or existing feature CSVs were changed.")
