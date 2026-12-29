
import numpy as np
from pathlib import Path

p = Path.home() / "Documents" / "STEW" / "STEW Dataset" / "sub13_hi.txt"
x = np.loadtxt(p)

fs = 128
start = 142 * fs
end = 145 * fs

channels = {"FC5": 3, "T8": 9}

for name, j in channels.items():
    s = x[start:end, j]

    # Find consecutive runs of identical values
    changes = np.where(np.diff(s) != 0)[0] + 1
    boundaries = np.r_[0, changes, len(s)]

    runs = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        length = b - a
        if length >= 3:
            runs.append((
                length,
                float(s[a]),
                (start + a) / fs
            ))

    runs.sort(reverse=True)

    print(f"\nChannel: {name}")
    print("Longest identical-value runs:")
    for length, value, time in runs[:10]:
        print(
            f"length={length}, "
            f"value={value}, "
            f"start_time={time:.4f}s, "
            f"duration={length / fs:.4f}s"
        )

