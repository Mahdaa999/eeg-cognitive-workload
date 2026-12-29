
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

base_dir = Path.home() / "Documents" / "STEW"
matches = list(base_dir.rglob("sub01_lo.txt"))

if not matches:
    raise FileNotFoundError("Could not find sub01_lo.txt")

data_dir = matches[0].parent

# Channels to visualize (zero-based column indices)
channels = {
    "AF3 (column 1)": 0,
    "F3 (column 3)": 2,
    "O1 (column 7)": 6,
}

sampling_rate = 128
seconds_to_plot = 10
n_samples = seconds_to_plot * sampling_rate

fig, axes = plt.subplots(2, 1, figsize=(12, 7))

for ax, filename, condition in zip(
    axes,
    ["sub01_lo.txt", "sub01_hi.txt"],
    ["Rest (lo)", "Multitasking (hi)"]
):
    data = np.loadtxt(data_dir / filename)
    time = np.arange(n_samples) / sampling_rate

    for label, col in channels.items():
        signal = data[:n_samples, col]

        # Center only for visualization; original data is unchanged
        signal = signal - np.mean(signal)

        ax.plot(time, signal, label=label, linewidth=0.8)

    ax.set_title(condition)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Signal - channel mean")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()

output_path = Path.home() / "Documents" / "EEG_Project" / "eeg_comparison.png"
plt.savefig(output_path, dpi=150)
print("Plot saved to:", output_path)
plt.show()

