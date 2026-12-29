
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

FS = 128
WINDOW_SECONDS = 4
SAMPLES_PER_WINDOW = FS * WINDOW_SECONDS


def load_file(filename):
    path = DATA / filename
    return np.loadtxt(path)


def plot_subject13():
    filename = "sub13_hi.txt"
    data = load_file(filename)

    # Window 36, counting from 1
    window_number = 36
    start = (window_number - 1) * SAMPLES_PER_WINDOW
    end = start + SAMPLES_PER_WINDOW

    segment = data[start:end, :]
    times = np.arange(start, end) / FS

    fig, axes = plt.subplots(
        7, 2, figsize=(15, 17), sharex=True
    )

    for channel_idx, ax in enumerate(axes.flat):
        signal = segment[:, channel_idx]
        ax.plot(times, signal, linewidth=0.7)
        ax.set_title(CHANNELS[channel_idx])
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Subject 13 — Task — Window 36 — All 14 Channels",
        fontsize=14
    )
    fig.supxlabel("Time (seconds)")
    fig.supylabel("Raw value")
    fig.tight_layout()

    path = OUT / "subject13_window36_all_channels.png"
    fig.savefig(path, dpi=160)
    print(f"Saved: {path}")


def plot_subject34_t7():
    filename = "sub34_hi.txt"
    data = load_file(filename)

    # T7 is channel index 4
    channel_idx = CHANNELS.index("T7")

    fig, axes = plt.subplots(
        8, 1, figsize=(13, 15), sharex=True
    )

    for ax, window_number in zip(axes, range(17, 25)):
        start = (window_number - 1) * SAMPLES_PER_WINDOW
        end = start + SAMPLES_PER_WINDOW

        segment = data[start:end, channel_idx]
        times = np.arange(start, end) / FS

        ax.plot(times, segment, linewidth=0.8)
        ax.set_ylabel("Raw")
        ax.set_title(f"T7 — Window {window_number}")
        ax.grid(True, alpha=0.25)

    fig.supxlabel("Time (seconds)")
    fig.suptitle("Subject 34 — Task — T7, Windows 17–24")
    fig.tight_layout()

    path = OUT / "subject34_T7_windows17_24.png"
    fig.savefig(path, dpi=160)
    print(f"Saved: {path}")


def plot_largest_jumps():
    files = [
        "sub13_hi.txt",
        "sub33_hi.txt",
        "sub01_lo.txt"
    ]

    fig, axes = plt.subplots(
        len(files), 1, figsize=(13, 10)
    )

    for ax, filename in zip(axes, files):
        data = load_file(filename)

        differences = np.abs(np.diff(data, axis=0))
        sample_idx, channel_idx = np.unravel_index(
            np.argmax(differences), differences.shape
        )

        jump_time = (sample_idx + 1) / FS
        channel = CHANNELS[channel_idx]

        # Show two seconds before and after the jump
        half = 2 * FS
        start = max(0, sample_idx - half)
        end = min(len(data), sample_idx + half + 2)

        times = np.arange(start, end) / FS
        signal = data[start:end, channel_idx]

        ax.plot(times, signal, linewidth=0.8)
        ax.axvline(jump_time, linestyle="--")
        ax.set_title(
            f"{filename} | {channel} | "
            f"Jump={differences[sample_idx, channel_idx]:.1f}"
        )
        ax.set_ylabel("Raw value")
        ax.grid(True, alpha=0.25)

        print(
            f"{filename}: channel={channel}, "
            f"time={jump_time:.3f}s, "
            f"jump={differences[sample_idx, channel_idx]:.3f}"
        )

    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()

    path = OUT / "largest_jumps_comparison.png"
    fig.savefig(path, dpi=160)
    print(f"Saved: {path}")


if __name__ == "__main__":
    plot_subject13()
    plot_subject34_t7()
    plot_largest_jumps()
    plt.show()

