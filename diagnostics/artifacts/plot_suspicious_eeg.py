from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"
OUT = Path.home() / "Documents" / "EEG_Project" / "diagnostic_plots"
OUT.mkdir(parents=True, exist_ok=True)

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]
FS = 128
WINDOW_SIZE = 4 * FS

# Participant, 4-second window index, channels to plot
CASES = [
    (13, 35, ["F4", "P8", "FC6", "T8"]),
    (13, 36, ["F4", "P8", "FC6", "T8"]),
    (33, 36, ["T7", "FC6", "F8", "FC5"]),
    (34, 5,  ["T7"]),
    (34, 21, ["T7"]),
    (38, 24, ["F3"]),
]

for subject, window, selected_channels in CASES:
    path = DATA / f"sub{subject:02d}_hi.txt"
    raw = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=float)

    start = window * WINDOW_SIZE
    segment = raw[start:start + WINDOW_SIZE].copy()

    if len(segment) != WINDOW_SIZE:
        print(f"Skipping subject {subject}, window {window}: incomplete window")
        continue

    # Center each channel within this window for visual inspection.
    segment -= segment.mean(axis=0, keepdims=True)
    time = np.arange(WINDOW_SIZE) / FS

    fig, axes = plt.subplots(
        len(selected_channels), 1,
        figsize=(11, 2.5 * len(selected_channels)),
        sharex=True
    )
    axes = np.atleast_1d(axes)

    for ax, channel in zip(axes, selected_channels):
        idx = CHANNELS.index(channel)
        signal = segment[:, idx]
        ax.plot(time, signal, linewidth=0.8)
        ax.set_ylabel(f"{channel}\n(centered)")
        ax.grid(True, alpha=0.3)

        print(
            f"Subject {subject}, window {window}, {channel}: "
            f"min={signal.min():.2f}, max={signal.max():.2f}, "
            f"std={signal.std():.2f}, "
            f"peak-to-peak={np.ptp(signal):.2f}"
        )

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(f"Subject {subject} — task window {window}")
    fig.tight_layout()

    output = OUT / f"subject_{subject}_window_{window}.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", output)

print(f"\nPlots saved in: {OUT}")
