from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

FS = 128
WINDOW_SIZE = 4 * FS

# The strongest cases found in the previous screening.
CASES = [
    (13, 36, "F4"),
    (13, 36, "P8"),
    (34, 21, "T7"),
    (33, 36, "FC6"),
    (38, 24, "F3"),
]

for subject, window, channel in CASES:
    path = DATA / f"sub{subject:02d}_hi.txt"
    x = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=float)

    j = CHANNELS.index(channel)
    start = window * WINDOW_SIZE
    segment = x[start:start + WINDOW_SIZE, j]

    # Largest sample-to-sample change in this window.
    differences = np.abs(np.diff(segment))
    k = int(np.argmax(differences))

    print("\n" + "=" * 60)
    print(f"Subject {subject}, window {window}, channel {channel}")
    print("=" * 60)
    print("Window min/max:", segment.min(), segment.max())
    print("Window standard deviation:", segment.std())
    print("Largest adjacent-sample change:", differences[k])
    print("Approximate time within window:", round((k + 1) / FS, 4), "seconds")

    # Show nearby samples to see the shape of the change.
    lo = max(0, k - 5)
    hi = min(len(segment), k + 8)
    print("\nNearby raw samples:")
    for idx in range(lo, hi):
        print(f"sample {idx:3d} | time {idx / FS:.4f}s | value {segment[idx]:.6f}")

    # Check whether the suspected upper value recurs in the entire recording.
    count_near_upper = int(np.sum(np.isclose(x, 8401.54, atol=0.02)))
    print("\nSamples near 8401.54 across all channels:", count_near_upper)

print("\nInspection complete. No files were changed.")
