from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path.home() / "Documents" / "EEG_Project"
DATA = BASE.parent / "STEW" / "STEW Dataset"

RATINGS_FILE = DATA / "ratings.txt"
FEATURE_FILES = {
    "original": BASE / "eeg_features.csv",
    "filtered": BASE / "eeg_features_filtered.csv",
}


def subject_id(value):
    """Convert values such as 1, '1', and 'sub01' to the same ID."""
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else np.nan


# Read ratings: columns are subject, rest_rating, task_rating.
ratings = pd.read_csv(
    RATINGS_FILE,
    header=None,
    names=["subject", "rest_rating", "task_rating"]
)
ratings["subject"] = ratings["subject"].map(subject_id)
ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)

cv = KFold(n_splits=5, shuffle=True, random_state=42)
all_results = []
all_predictions = []

for version, file_path in FEATURE_FILES.items():
    print(f"\n--- {version.upper()} ---")

    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)

    required = {"subject", "condition"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{file_path.name}: expected columns {required}; "
            f"found {df.columns.tolist()}"
        )

    df["subject"] = df["subject"].map(subject_id)
    df["condition"] = df["condition"].astype(str).str.lower().str.strip()

    # Use task recordings only; 'hi' is the recording condition,
    # not the participant's subjective workload label.
    task = df[df["condition"] == "hi"].copy()
    task = task.dropna(subset=["subject"])
    task["subject"] = task["subject"].astype(int)

    metadata = {"subject", "condition", "window", "window_index"}
    feature_cols = [
        col for col in task.columns
        if col.lower() not in metadata
        and pd.api.types.is_numeric_dtype(task[col])
    ]

    if not feature_cols:
        raise ValueError("No numeric feature columns found.")

    # One row per participant: mean of their task-window features.
    participant_features = (
        task.groupby("subject")[feature_cols]
        .mean()
        .reset_index()
    )

    data = participant_features.merge(
        ratings[["subject", "task_rating"]],
        on="subject",
        how="inner",
        validate="one_to_one"
    )

    X = data[feature_cols]
    y = data["task_rating"].to_numpy()
    ids = data["subject"].to_numpy()

    print(f"Participants: {len(data)}")
    print(f"Features: {len(feature_cols)}")
    print(f"Rating range: {y.min():.0f}-{y.max():.0f}")
    print(f"Mean rating: {y.mean():.3f}")

    models = {
        "mean_baseline": make_pipeline(
            SimpleImputer(strategy="median"),
            DummyRegressor(strategy="mean")
        ),
        "ridge_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0)
        ),
    }

    for model_name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=cv)

        mae = mean_absolute_error(y, pred)
        rmse = np.sqrt(mean_squared_error(y, pred))
        rho = spearmanr(y, pred).statistic

        all_results.append({
            "features": version,
            "model": model_name,
            "n_participants": len(data),
            "n_features": len(feature_cols),
            "MAE": mae,
            "RMSE": rmse,
            "Spearman_rho": rho,
        })

        print(
            f"{model_name}: MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, Spearman={rho:.3f}"
        )

        if model_name == "ridge_regression":
            for sid, actual, predicted in zip(ids, y, pred):
                all_predictions.append({
                    "features": version,
                    "subject": sid,
                    "actual_rating": actual,
                    "predicted_rating": predicted,
                    "absolute_error": abs(actual - predicted),
                })

if not all_results:
    raise RuntimeError("No results produced. Check the input file paths.")

results = pd.DataFrame(all_results)
results.to_csv(BASE / "regression_results.csv", index=False)

predictions = pd.DataFrame(all_predictions)
predictions.to_csv(
    BASE / "regression_participant_predictions.csv",
    index=False
)

print("\n=== FINAL RESULTS ===")
print(results.round(3).to_string(index=False))
print("\nSaved:")
print(BASE / "regression_results.csv")
print(BASE / "regression_participant_predictions.csv")
