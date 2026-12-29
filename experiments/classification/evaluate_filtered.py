
from pathlib import Path
import re

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

PROJECT_DIR = Path.home() / "Documents" / "EEG_Project"
DATA_DIR = Path.home() / "Documents" / "STEW"

FEATURE_FILE = PROJECT_DIR / "eeg_features_filtered.csv"

# Load filtered features
df = pd.read_csv(FEATURE_FILE)

# Locate ratings file
rating_files = list(DATA_DIR.rglob("ratings.txt"))
if not rating_files:
    raise FileNotFoundError(
        "ratings.txt was not found under ~/Documents/STEW"
    )

ratings_raw = pd.read_csv(
    rating_files[0],
    sep=r"\s+",
    header=None,
    comment="#",
    engine="python",
)

if ratings_raw.shape[1] < 3:
    raise ValueError(
        "ratings.txt must contain subject ID, rest rating, "
        "and task rating."
    )

ratings = ratings_raw.iloc[:, :3].copy()
ratings.columns = ["subject_raw", "rest_rating", "task_rating"]

# Convert IDs such as 1 or sub01 to integer subject numbers
ratings["subject"] = ratings["subject_raw"].astype(str).apply(
    lambda value: (
        int(match.group())
        if (match := re.search(r"\d+", value))
        else np.nan
    )
)

ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)

# Remove possible header rows and participants without ratings
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)

# Operational labels:
# 0 = task rating 4–6; 1 = task rating 7–9
ratings = ratings[
    ratings["task_rating"].between(4, 9)
].copy()

ratings["target"] = np.where(
    ratings["task_rating"] >= 7, 1, 0
)

if ratings["subject"].duplicated().any():
    raise ValueError("Duplicate subject IDs found in ratings.txt")

target_by_subject = ratings.set_index("subject")["target"].to_dict()

# Use task/high-condition recordings only
df = df[df["condition"] == "hi"].copy()
df = df[df["subject"].isin(target_by_subject)].copy()
df["target"] = df["subject"].map(target_by_subject).astype(int)

feature_columns = [
    col for col in df.columns
    if col not in ["subject", "condition", "window", "target"]
]

X = df[feature_columns]
y = df["target"].to_numpy()
groups = df["subject"].to_numpy()

print("Participants:", df["subject"].nunique())
print("Windows:", len(df))
print("Features:", len(feature_columns))
print(
    "Participants by class:",
    ratings["target"].value_counts().sort_index().to_dict()
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    ),
    "SVM RBF": SVC(
        kernel="rbf",
        class_weight="balanced",
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}

cv = GroupKFold(n_splits=5)
all_results = []
all_predictions = []

for model_name, model in models.items():
    participant_predictions = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        model.fit(X.iloc[train_idx], y[train_idx])
        predictions = model.predict(X.iloc[test_idx])

        fold_df = pd.DataFrame({
            "subject": groups[test_idx],
            "true_label": y[test_idx],
            "predicted_label": predictions,
        })

        # One final prediction per participant:
        # majority vote across that participant's windows
        for subject, part in fold_df.groupby("subject"):
            true_label = int(part["true_label"].iloc[0])
            predicted_label = int(
                part["predicted_label"].mode().iloc[0]
            )

            participant_predictions.append({
                "model": model_name,
                "fold": fold,
                "subject": int(subject),
                "true_label": true_label,
                "predicted_label": predicted_label,
            })

    pred_df = pd.DataFrame(participant_predictions)
    true_values = pred_df["true_label"]
    predicted_values = pred_df["predicted_label"]

    accuracy = accuracy_score(true_values, predicted_values)
    balanced_acc = balanced_accuracy_score(
        true_values, predicted_values
    )
    f1_high = f1_score(
        true_values, predicted_values, zero_division=0
    )
    cm = confusion_matrix(
        true_values, predicted_values, labels=[0, 1]
    )

    print(f"\n{'=' * 55}")
    print(model_name)
    print(f"Accuracy:          {accuracy:.3f}")
    print(f"Balanced accuracy: {balanced_acc:.3f}")
    print(f"F1 (high workload): {f1_high:.3f}")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(cm)
    print(
        classification_report(
            true_values,
            predicted_values,
            labels=[0, 1],
            target_names=["Moderate (4–6)", "High (7–9)"],
            zero_division=0,
        )
    )

    all_results.append({
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "f1_high": f1_high,
        "moderate_recall": cm[0, 0] / max(cm[0].sum(), 1),
        "high_recall": cm[1, 1] / max(cm[1].sum(), 1),
    })

    all_predictions.append(pred_df)

results_df = pd.DataFrame(all_results)
results_path = PROJECT_DIR / "filtered_model_results.csv"
results_df.to_csv(results_path, index=False)

predictions_path = PROJECT_DIR / "filtered_participant_predictions.csv"
pd.concat(all_predictions, ignore_index=True).to_csv(
    predictions_path, index=False
)

print("\nSaved results to:", results_path)
print("Saved participant predictions to:", predictions_path)

