from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

project_dir = Path.home() / "Documents" / "EEG_Project"
data = pd.read_csv(project_dir / "eeg_features.csv")

base_dir = Path.home() / "Documents" / "STEW"
rating_files = list(base_dir.rglob("ratings.txt"))

if not rating_files:
    raise FileNotFoundError("ratings.txt پیدا نشد.")

ratings = pd.read_csv(
    rating_files[0],
    header=None,
    names=["subject", "rest_rating", "task_rating"],
    skipinitialspace=True
)

ratings["subject"] = pd.to_numeric(
    ratings["subject"], errors="coerce"
)
ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)

data = data[data["condition"] == "hi"].merge(
    ratings[["subject", "task_rating"]],
    on="subject",
    how="inner"
)

data = data[data["task_rating"].between(4, 9)].copy()
data["group"] = np.where(
    data["task_rating"] >= 7, "High", "Moderate"
)

feature_cols = [
    col for col in data.columns
    if col.endswith(("_theta", "_alpha", "_beta"))
]

# میانگین پنجره‌ها برای هر شرکت‌کننده
participant_data = data.groupby(
    ["subject", "group"], as_index=False
)[feature_cols].mean()

print("Participants:", participant_data["subject"].nunique())
print("\nFeature comparison: High vs Moderate")
print("P-values are exploratory; multiple-test correction is not applied.\n")

results = []

for feature in feature_cols:
    high = participant_data.loc[
        participant_data["group"] == "High", feature
    ].dropna()

    moderate = participant_data.loc[
        participant_data["group"] == "Moderate", feature
    ].dropna()

    if len(high) > 0 and len(moderate) > 0:
        _, p_value = mannwhitneyu(
            high, moderate, alternative="two-sided"
        )

        results.append({
            "feature": feature,
            "high_mean": high.mean(),
            "moderate_mean": moderate.mean(),
            "p_value": p_value
        })

results_df = pd.DataFrame(results).sort_values("p_value")

output_path = project_dir / "feature_comparison.csv"
results_df.to_csv(output_path, index=False)

print(results_df.head(15).round(5).to_string(index=False))
print("\nSaved to:", output_path)
