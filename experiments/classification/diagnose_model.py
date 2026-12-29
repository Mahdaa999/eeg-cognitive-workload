from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)

project_dir = Path.home() / "Documents" / "EEG_Project"
base_dir = Path.home() / "Documents" / "STEW"

# Load the original feature set
features = pd.read_csv(project_dir / "eeg_features.csv")

rating_files = list(base_dir.rglob("ratings.txt"))
if not rating_files:
    raise FileNotFoundError("ratings.txt was not found.")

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

# Use multitasking recordings and available task ratings
df = features[features["condition"] == "hi"].merge(
    ratings[["subject", "task_rating"]],
    on="subject",
    how="inner"
)

df = df[df["task_rating"].between(4, 9)].copy()
df["target"] = (df["task_rating"] >= 7).astype(int)

feature_cols = [
    c for c in df.columns
    if c.endswith(("_theta", "_alpha", "_beta"))
]

X = df[feature_cols]
y = df["target"].astype(int)
groups = df["subject"]

cv = GroupKFold(n_splits=5)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

# Every participant is held out from training in exactly one fold.
window_rows = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups=groups), start=1
):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train = y.iloc[train_idx]

    train_subjects = set(groups.iloc[train_idx])
    test_subjects = set(groups.iloc[test_idx])

    assert train_subjects.isdisjoint(test_subjects)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    for idx, prediction in zip(test_idx, predictions):
        window_rows.append({
            "subject": int(groups.iloc[idx]),
            "true": int(y.iloc[idx]),
            "predicted_window": int(prediction),
            "fold": fold
        })

window_results = pd.DataFrame(window_rows)

# Aggregate window predictions into one prediction per participant.
participant_results = window_results.groupby("subject").agg(
    true=("true", "first"),
    predicted=("predicted_window",
               lambda s: int(s.mean() >= 0.5)),
    window_count=("predicted_window", "size"),
    window_positive_rate=("predicted_window", "mean"),
    fold=("fold", "first")
).reset_index()

participant_results["true_group"] = participant_results["true"].map(
    {0: "Moderate", 1: "High"}
)
participant_results["predicted_group"] = participant_results[
    "predicted"
].map({0: "Moderate", 1: "High"})

true = participant_results["true"]
pred = participant_results["predicted"]

print("\n=== Overall participant-level results ===")
print("Participants:", len(participant_results))
print("Accuracy:", round(accuracy_score(true, pred), 3))
print("Balanced accuracy:", round(
    balanced_accuracy_score(true, pred), 3
))
print("F1 (High class):", round(
    f1_score(true, pred, zero_division=0), 3
))
print("Recall - Moderate:", round(
    recall_score(true, pred, pos_label=0, zero_division=0), 3
))
print("Recall - High:", round(
    recall_score(true, pred, pos_label=1, zero_division=0), 3
))

print("\nConfusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(true, pred, labels=[0, 1]))

print("\nClassification report:")
print(classification_report(
    true,
    pred,
    labels=[0, 1],
    target_names=["Moderate", "High"],
    zero_division=0
))

# Majority-class baseline
majority_baseline = max((y == 0).sum(), (y == 1).sum()) / len(y)
print("\nMajority-class baseline accuracy:", round(majority_baseline, 3))
print("Balanced-accuracy reference for a constant classifier: 0.500")

# Results by held-out fold
fold_rows = []

for fold, part in participant_results.groupby("fold"):
    fold_rows.append({
        "fold": fold,
        "participants": len(part),
        "accuracy": accuracy_score(part["true"], part["predicted"]),
        "balanced_accuracy": balanced_accuracy_score(
            part["true"], part["predicted"]
        )
    })

fold_results = pd.DataFrame(fold_rows)

print("\n=== Results by held-out fold ===")
print(fold_results.round(3).to_string(index=False))

pred_path = project_dir / "participant_predictions_v1_logreg.csv"
fold_path = project_dir / "fold_results_v1_logreg.csv"

participant_results.to_csv(pred_path, index=False)
fold_results.to_csv(fold_path, index=False)

print("\nSaved participant predictions to:", pred_path)
print("Saved fold results to:", fold_path)
