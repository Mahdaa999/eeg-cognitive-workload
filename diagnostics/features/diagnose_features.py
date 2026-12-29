import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path.home() / "Documents" / "EEG_Project"

FILES = {
    "original": BASE / "eeg_features.csv",
    "filtered": BASE / "eeg_features_filtered.csv",
}

METADATA = {
    "subject", "subject_id", "participant", "participant_id",
    "condition", "window", "window_index", "rating",
    "task_rating", "rest_rating", "label", "target"
}

def get_id(value):
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else np.nan

for version, path in FILES.items():
    print("\n" + "=" * 65)
    print(f"DATASET: {version.upper()}")
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("\n1. File shape:", df.shape)
    print("Columns:")
    print(df.columns.tolist())

    required = {"subject", "condition"}
    if not required.issubset(df.columns):
        print("ERROR: Missing subject or condition column.")
        continue

    df["subject"] = df["subject"].map(get_id)
    df["condition"] = (
        df["condition"].astype(str).str.lower().str.strip()
    )

    task = df[
        (df["condition"] == "hi") & df["subject"].notna()
    ].copy()
    task["subject"] = task["subject"].astype(int)

    feature_cols = [
        c for c in task.columns
        if c.lower() not in METADATA
        and pd.api.types.is_numeric_dtype(task[c])
    ]

    print("\n2. Task rows:", len(task))
    print("Unique participants:", task["subject"].nunique())
    print("Numeric feature count:", len(feature_cols))
    print("Feature names:")
    print(feature_cols)

    if len(feature_cols) != 42:
        print(
            "\nWARNING: Expected 42 features, but found",
            len(feature_cols)
        )

    X = task[feature_cols].replace([np.inf, -np.inf], np.nan)

    print("\n3. Missing/non-finite values per feature:")
    missing = X.isna().sum()
    print(missing[missing > 0].to_string() if missing.any()
          else "None")

    print("\n4. Feature distributions across task windows:")
    stats = X.describe().T
    stats["missing"] = X.isna().sum()
    stats["zero_std"] = X.std().fillna(0) == 0
    stats["range"] = stats["max"] - stats["min"]
    stats = stats.sort_values("std", ascending=False)

    print(stats.round(4).to_string())

    stats.to_csv(BASE / f"diagnostics_{version}_feature_stats.csv")

    # Average windows first: one row per participant.
    participant_X = (
        task.groupby("subject")[feature_cols]
        .mean()
        .replace([np.inf, -np.inf], np.nan)
    )

    print("\n5. Participant-level feature distribution:")
    print("Participant matrix shape:", participant_X.shape)

    # Robust outlier screening using median absolute deviation.
    med = participant_X.median()
    mad = (participant_X - med).abs().median()
    robust_z = 0.6745 * (participant_X - med).div(
        mad.replace(0, np.nan)
    )

    outlier_counts = (robust_z.abs() > 3.5).sum(axis=1)
    outlier_report = pd.DataFrame({
        "subject": participant_X.index,
        "features_with_robust_z_over_3_5": outlier_counts.values,
        "largest_absolute_robust_z": (
            robust_z.abs().max(axis=1).values
        ),
    }).sort_values(
        "largest_absolute_robust_z", ascending=False
    )

    print("\nParticipants with most unusual feature values:")
    print(outlier_report.head(10).round(3).to_string(index=False))

    outlier_report.to_csv(
        BASE / f"diagnostics_{version}_participant_outliers.csv",
        index=False
    )

    # Find feature values with the largest absolute magnitude.
    long_X = participant_X.abs().stack().sort_values(ascending=False)
    print("\nLargest absolute participant-level feature values:")
    print(long_X.head(10).to_string())

print("\n\nDiagnostic files saved in:", BASE)
print("No original dataset files were modified.")
