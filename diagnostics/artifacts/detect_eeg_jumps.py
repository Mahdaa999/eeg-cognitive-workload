from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"
OUT = Path.home() / "Documents" / "EEG_Project"

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

FS = 128
WINDOW_SIZE = 4 * FS
SUBJECTS = [13, 33, 34, 38]

results = []

for subject in SUBJECTS:
    path = DATA / f"sub{subject:02d}_hi.txt"
    raw = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=float)

    if raw.shape[1] != len(CHANNELS) or not np.isfinite(raw).all():
        print(f"Skipping subject {subject}: unexpected shape or invalid values")
        continue

    # First differences help identify abrupt sample-to-sample changes.
    diff = np.diff(raw, axis=0)

    # Robust scale estimate for each channel.
    med = np.median(diff, axis=0)
    mad = np.median(np.abs(diff - med), axis=0)
    scale = 1.4826 * mad

    # Avoid division by zero for constant channels.
    scale[scale == 0] = np.nan
    score = np.abs(diff - med) / scale

    n_windows = len(raw) // WINDOW_SIZE

    for w in range(n_windows):
        start = w * WINDOW_SIZE
        end = min((w + 1) * WINDOW_SIZE - 1, len(diff))
        window_score = score[start:end]

        for i, channel in enumerate(CHANNELS):
            valid = window_score[:, i]
            valid = valid[np.isfinite(valid)]

            results.append({
                "subject": subject,
                "window": w,
                "channel": channel,
                "jumps_over_8": int(np.sum(valid > 8)),
                "max_robust_score": (
                    round(float(valid.max()), 2) if len(valid) else np.nan
                ),
            })

df = pd.DataFrame(results)
output = OUT / "eeg_jump_screening.csv"
df.to_csv(output, index=False)

print("\nTop 20 windows/channels by count of abrupt changes:")
print(
    df.sort_values(
        ["jumps_over_8", "max_robust_score"],
        ascending=False
    ).head(20).to_string(index=False)
)

print(f"\nSaved report: {output}")
print("This is a screening heuristic, not an automatic artifact diagnosis.")
print("Raw EEG files were not modified.")
