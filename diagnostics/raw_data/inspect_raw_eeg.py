from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

FS = 128
WINDOW_SECONDS = 4
WINDOW_SIZE = FS * WINDOW_SECONDS

SUBJECTS = [13, 33, 34, 38]

for subject in SUBJECTS:
    path = DATA / f"sub{subject:02d}_hi.txt"

    print("\n" + "=" * 70)
    print(f"SUBJECT {subject} | {path.name}")
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    # STEW text files contain 14 channel columns.
    raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    raw = raw.apply(pd.to_numeric, errors="coerce")
    x = raw.to_numpy(dtype=float)

    print("Raw shape:", x.shape)
    print("Expected channel count:", len(CHANNELS))

    if x.shape[1] != len(CHANNELS):
        print("WARNING: Column count differs from expected channel count.")
        continue

    print("NaN count:", np.isnan(x).sum())
    print("Inf count:", np.isinf(x).sum())

    if not np.isfinite(x).all():
        print("Non-finite values found; skipping amplitude calculations.")
        continue

    # Whole-recording statistics by channel.
    whole = pd.DataFrame({
        "channel": CHANNELS,
        "mean": x.mean(axis=0),
        "std": x.std(axis=0),
        "min": x.min(axis=0),
        "max": x.max(axis=0),
        "peak_to_peak": np.ptp(x, axis=0),
    })

    print("\nChannels with largest peak-to-peak amplitude:")
    print(
        whole.sort_values("peak_to_peak", ascending=False)
        .head(8).round(4).to_string(index=False)
    )

    # Match the 4-second windows used in feature extraction.
    n_windows = len(x) // WINDOW_SIZE
    records = []

    for w in range(n_windows):
        segment = x[w * WINDOW_SIZE:(w + 1) * WINDOW_SIZE]

        # Same per-window mean removal as the feature pipeline.
        centered = segment - segment.mean(axis=0, keepdims=True)

        for i, channel in enumerate(CHANNELS):
            records.append({
                "window": w,
                "channel": channel,
                "std": centered[:, i].std(),
                "peak_to_peak": np.ptp(centered[:, i]),
                "max_abs": np.abs(centered[:, i]).max(),
            })

    stats = pd.DataFrame(records)

    print("\nWindows/channels with largest peak-to-peak amplitude:")
    print(
        stats.nlargest(12, "peak_to_peak")
        .round(4).to_string(index=False)
    )

    stats.to_csv(
        Path.home() / "Documents" / "EEG_Project"
        / f"raw_eeg_diagnostics_subject_{subject}.csv",
        index=False
    )

print("\nFinished. Raw files were not modified.")
