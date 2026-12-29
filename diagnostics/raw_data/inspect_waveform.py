
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Documents" / "STEW" / "STEW Dataset"

FS = 128
WINDOW_SECONDS = 4
WINDOW_NUMBER = 36  # شماره پنجره؛ شمارش از 1 شروع می‌شود

CHANNELS = {
    "F4": 11,
    "P8": 8,
}

FILES = [
    ("sub13_hi.txt", "Subject 13 — task"),
    ("sub01_lo.txt", "Subject 01 — rest"),
]

start = (WINDOW_NUMBER - 1) * FS * WINDOW_SECONDS
end = start + FS * WINDOW_SECONDS
time = np.arange(FS * WINDOW_SECONDS) / FS

fig, axes = plt.subplots(
    len(FILES), len(CHANNELS),
    figsize=(13, 7),
    squeeze=False
)

for row, (filename, title) in enumerate(FILES):
    path = DATA_DIR / filename
    data = np.loadtxt(path)

    segment = data[start:end, :]

    if len(segment) != FS * WINDOW_SECONDS:
        raise ValueError(f"Window is incomplete: {filename}")

    for col, (channel, channel_index) in enumerate(CHANNELS.items()):
        signal = segment[:, channel_index]

        # Remove the segment mean for visualization only.
        centered_signal = signal - np.mean(signal)

        ax = axes[row, col]
        ax.plot(time, centered_signal, linewidth=0.8)
        ax.set_title(f"{title} — {channel}")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (original units, centered)")
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

