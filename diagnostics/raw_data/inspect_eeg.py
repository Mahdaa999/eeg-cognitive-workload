
from pathlib import Path
import numpy as np

# Find the EEG dataset folder
base_dir = Path.home() / "Documents" / "STEW"

matches = list(base_dir.rglob("sub01_lo.txt"))

if not matches:
    print("ERROR: sub01_lo.txt was not found.")
    print("Please check the STEW dataset folder.")
else:
    data_dir = matches[0].parent
    print("Dataset folder:", data_dir)

    channels = [
        "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
        "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
    ]

    for filename in ["sub01_lo.txt", "sub01_hi.txt"]:
        path = data_dir / filename

        if not path.exists():
            print(f"\nMissing file: {filename}")
            continue

        data = np.loadtxt(path)

        print(f"\n--- {filename} ---")
        print("Shape (samples, channels):", data.shape)
        print("Duration at 128 Hz:", round(data.shape[0] / 128, 2), 
"seconds")
        print("Missing values (NaN):", np.isnan(data).any())
        print("Infinite values:", np.isinf(data).any())
        print("All values finite:", np.isfinite(data).all())

        print("\nMean value per channel:")
        for name, value in zip(channels, data.mean(axis=0)):
            print(f"{name}: {value:.2f}")


