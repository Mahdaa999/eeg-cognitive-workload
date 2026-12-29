import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path.home() / "Documents" / "EEG_Project"
DATA = BASE.parent / "STEW" / "STEW Dataset"

ratings = pd.read_csv(
    DATA / "ratings.txt",
    header=None,
    names=["subject", "rest_rating", "task_rating"]
)

def get_id(value):
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else np.nan

ratings["subject"] = ratings["subject"].map(get_id)
ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

files = {
    "original": BASE / "eeg_features.csv",
    "filtered": BASE / "eeg_features_filtered.csv",
}

for version, path in files.items():
    df = pd.read_csv(path)
    df["subject"] = df["subject"].map(get_id)
    df["condition"] = df["condition"].astype(str).str.lower().str.strip()

    task = df[df["condition"] == "hi"].dropna(subset=["subject"]).copy()
    task["subject"] = task["subject"].astype(int)

    metadata = {"subject", "condition", "window", "window_index"}
    feature_cols = [
        c for c in task.columns
        if c.lower() not in metadata
        and pd.api.types.is_numeric_dtype(task[c])
    ]

    participant_features = (
        task.groupby("subject")[feature_cols].mean().reset_index()
    )
    data = participant_features.merge(
        ratings[["subject", "task_rating"]],
        on="subject", how="inner", validate="one_to_one"
    )

    X = data[feature_cols]
    y = data["task_rating"].to_numpy()

    print(f"\n--- {version.upper()} | n={len(data)} ---")

    for alpha in [1, 100, 1000]:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=alpha)
        )

        pred = cross_val_predict(model, X, y, cv=cv)
        mae = mean_absolute_error(y, pred)
        rmse = np.sqrt(mean_squared_error(y, pred))
        rho = spearmanr(y, pred).statistic

        results.append({
            "features": version,
            "alpha": alpha,
            "MAE": mae,
            "RMSE": rmse,
            "Spearman_rho": rho,
            "pred_min": pred.min(),
            "pred_max": pred.max(),
        })

        print(
            f"alpha={alpha:4}: MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, Spearman={rho:.3f}, "
            f"prediction range=[{pred.min():.2f}, {pred.max():.2f}]"
        )

out = pd.DataFrame(results)
out.to_csv(BASE / "ridge_alpha_comparison.csv", index=False)

print("\n=== COMPARISON TABLE ===")
print(out.round(3).to_string(index=False))
print("\nSaved:", BASE / "ridge_alpha_comparison.csv")
