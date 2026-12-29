import numpy as np
from pathlib import Path

p = Path.home() / "Documents" / "STEW" / "STEW Dataset" / "sub13_hi.txt"
x = np.loadtxt(p)

fs = 128
runs = [
    ("FC5", 3, 143.5781, 46),
    ("FC5", 3, 143.1328, 26),
    ("T8", 9, 143.7891, 67),
]

for name, j, t, length in runs:
    i = round(t * fs)
    last = i + length - 1

    print(f"\n{name}: start={i/fs:.4f}s, length={length}")
    for k in range(max(0, i-2), min(len(x), last+3)):
        print(f"{k/fs:.4f}s  {x[k, j]}")
 
