from pathlib import Path
import pandas as pd

BASE = Path.home() / "Documents" / "EEG_Project"

for version in ["original", "filtered"]:
    path = BASE / (
        "eeg_features.csv"
        if version == "original"
        else "eeg_features_filtered.csv"
    )

    df = pd.read_csv(path)
    df["condition"] = df["condition"].astype(str).str.lower().str.strip()
    task = df[df["condition"] == "hi"].copy()

    metadata = {"subject", "condition", "window", "window_index"}
    features = [
        c for c in task.columns
        if c.lower() not in metadata
        and pd.api.types.is_numeric_dtype(task[c])
    ]

    print("\n" + "=" * 60)
    print(version.upper())
    print("=" * 60)

    # Examine the feature with the largest previously observed values.
    for feature in ["T7_theta", "F4_theta", "F3_theta"]:
        if feature not in task.columns:
            continue

        print(f"\nTop 10 windows for {feature}:")
        cols = ["subject", "window", feature]
        print(
            task.nlargest(10, feature)[cols]
            .to_string(index=False)
        )

    # Summarize unusually large theta features per participant.
    theta_cols = [c for c in features if c.endswith("_theta")]
    by_subject = task.groupby("subject")[theta_cols].median()

    print("\nParticipant medians for theta features:")
    print(
        by_subject.assign(
            max_theta_median=by_subject.max(axis=1)
        )["max_theta_median"]
        .sort_values(ascending=False)
        .head(12)
        .round(3)
        .to_string()
    )

print("\nInspection complete. No files were changed.")
