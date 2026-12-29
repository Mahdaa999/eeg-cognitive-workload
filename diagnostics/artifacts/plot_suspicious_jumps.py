from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"
OUT = Path.home() / "Documents" / "EEG_Project"

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

FILES = ["sub13_hi.txt", "sub33_hi.txt", "sub01_lo.txt"]
FS = 128
HALF_WINDOW_SECONDS = 2

fig, axes = plt.subplots(len(FILES), 1, figsize=(12, 10))

for ax, filename in zip(axes, FILES):
    path = DATA / filename
    data = pd.read_csv(
        path, sep=r"\s+", header=None
    ).to_numpy(dtype=float)

    differences = np.abs(np.diff(data, axis=0))
    sample_idx, channel_idx = np.unravel_index(
        np.argmax(differences), differences.shape
    )

    # The jump lies between sample_idx and sample_idx + 1.
    jump_time = (sample_idx + 1) / FS
    channel = CHANNELS[channel_idx]

    half = HALF_WINDOW_SECONDS * FS
    start = max(0, sample_idx - half)
    end = min(len(data), sample_idx + half + 2)

    times = np.arange(start, end) / FS
    signal = data[start:end, channel_idx]

    ax.plot(times, signal, linewidth=0.8)
    ax.axvline(jump_time, linestyle="--")
    ax.set_title(
        f"{filename} | Channel {channel} | "
        f"Jump={differences[sample_idx, channel_idx]:.1f}"
    )
    ax.set_ylabel("Raw value")
    ax.grid(True, alpha=0.3)

    print(f"\n{filename}")
    print(f"Channel: {channel}")
    print(f"Time of largest jump: {jump_time:.3f} s")
    print(f"Value before: {data[sample_idx, channel_idx]:.3f}")
    print(f"Value after:  {data[sample_idx + 1, channel_idx]:.3f}")
    print(f"Jump size:    {differences[sample_idx, channel_idx]:.3f}")

axes[-1].set_xlabel("Time (seconds)")
fig.tight_layout()

output_path = OUT / "suspicious_jumps.png"
fig.savefig(output_path, dpi=160)
print(f"\nPlot saved to: {output_path}")

plt.show()
