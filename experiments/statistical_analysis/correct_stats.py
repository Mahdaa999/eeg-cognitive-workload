from pathlib import Path
import pandas as pd

project_dir = Path.home() / "Documents" / "EEG_Project"
input_path = project_dir / "feature_comparison.csv"

results = pd.read_csv(input_path)
results = results.dropna(subset=["p_value"]).copy()

# Benjamini-Hochberg FDR correction
results = results.sort_values("p_value").reset_index(drop=True)

m = len(results)
ranks = results.index + 1

results["p_adjusted_FDR"] = (
    results["p_value"] * m / ranks
).clip(upper=1)

# Enforce monotonic adjusted p-values
results["p_adjusted_FDR"] = (
    results["p_adjusted_FDR"][::-1]
    .cummin()[::-1]
)

results["significant_FDR_0.05"] = (
    results["p_adjusted_FDR"] < 0.05
)

output_path = project_dir / "feature_comparison_corrected.csv"
results.to_csv(output_path, index=False)

print("Number of features tested:", m)
print("\nTop 15 features after FDR correction:\n")
print(
    results[
        [
            "feature",
            "high_mean",
            "moderate_mean",
            "p_value",
            "p_adjusted_FDR",
            "significant_FDR_0.05",
        ]
    ].head(15).round(5).to_string(index=False)
)

print(
    "\nFeatures significant after FDR correction:",
    int(results["significant_FDR_0.05"].sum())
)
print("\nSaved to:", output_path)
