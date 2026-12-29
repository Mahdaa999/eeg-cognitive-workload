from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path.home() / "Documents" / "STEW" / "STEW Dataset"
OUTPUT = Path.home() / "Documents" / "EEG_Project"

CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]

TARGET_VALUE = 8401.54
TARGET_TOLERANCE = 0.02
JUMP_THRESHOLD = 1000.0

rows = []
missing = []
errors = []

for subject in range(1, 49):
    for condition in ["lo", "hi"]:
        path = DATA / f"sub{subject:02d}_{condition}.txt"

        if not path.exists():
            missing.append(str(path.name))
            continue

        try:
            data = pd.read_csv(
                path, sep=r"\s+", header=None
            ).to_numpy(dtype=float)

            if data.ndim != 2 or data.shape[1] != 14:
                errors.append(
                    f"{path.name}: unexpected shape {data.shape}"
                )
                continue

            if not np.isfinite(data).all():
                errors.append(
                    f"{path.name}: contains NaN or infinite values"
                )
                continue

            differences = np.abs(np.diff(data, axis=0))

            row = {
                "file": path.name,
                "subject": subject,
                "condition": condition,
                "samples": data.shape[0],
                "channels": data.shape[1],
                "global_min": float(data.min()),
                "global_max": float(data.max()),
                "global_std": float(data.std()),
                "near_zero_count": int(
                    np.sum(np.abs(data) < 0.01)
                ),
                "near_8401_count": int(
                    np.sum(
                        np.abs(data - TARGET_VALUE)
                        <= TARGET_TOLERANCE
                    )
                ),
                "max_abs_jump": float(differences.max()),
                "jumps_over_1000": int(
                    np.sum(differences > JUMP_THRESHOLD)
                ),
                "channels_std_over_500": int(
                    np.sum(data.std(axis=0) > 500)
                ),
            }

            rows.append(row)

        except Exception as exc:
            errors.append(f"{path.name}: {exc}")

if not rows:
    raise RuntimeError(
        f"No files were successfully checked. Dataset path: {DATA}"
    )

df = pd.DataFrame(rows)
csv_path = OUTPUT / "raw_data_audit.csv"
df.to_csv(csv_path, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

print("\n========== AUDIT SUMMARY ==========")
print(f"Dataset path: {DATA}")
print(f"Files successfully checked: {len(df)}")
print(f"Missing files: {len(missing)}")
print(f"Files with read/format errors: {len(errors)}")
print(f"Files containing near-8401.54 values: "
      f"{int((df['near_8401_count'] > 0).sum())}")
print(f"Files with jumps > 1000: "
      f"{int((df['jumps_over_1000'] > 0).sum())}")
print(f"Files with a channel SD > 500: "
      f"{int((df['channels_std_over_500'] > 0).sum())}")

print("\n========== LARGEST JUMPS ==========")
print(
    df.sort_values("max_abs_jump", ascending=False)
      [["file", "global_min", "global_max",
        "near_8401_count", "max_abs_jump",
        "jumps_over_1000"]]
      .head(15).to_string(index=False)
)

print("\n========== MOST NEAR-8401 VALUES ==========")
print(
    df.sort_values("near_8401_count", ascending=False)
      [["file", "near_8401_count", "global_min",
        "global_max", "max_abs_jump"]]
      .head(15).to_string(index=False)
)

if missing:
    print("\nMissing files:")
    print(", ".join(missing))

if errors:
    print("\nRead/format errors:")
    for error in errors:
        print(error)

print(f"\nFull report saved to: {csv_path}")
print("No source data or existing feature files were changed.")
