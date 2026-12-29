
from pathlib import Path
import re

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
f1_score

PROJECT = Path.home() / "Documents" / "EEG_Project"
DATA = Path.home() / "Documents" / "STEW"

# Read ratings
rating_file = next(DATA.rglob("ratings.txt"), None)
if rating_file is None:
    raise FileNotFoundError("ratings.txt not found")

raw = pd.read_csv(
    rating_file, sep=r"\s+", header=None,
    comment="#", engine="python"
)

ratings = raw.iloc[:, :3].copy()
ratings.columns = ["id", "rest_rating", "task_rating"]

ratings["subject"] = ratings["id"].astype(str).apply(
    lambda x: int(re.search(r"\d+", x).group())
    if re.search(r"\d+", x) else np.nan
)
ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)
ratings = ratings[ratings["task_rating"].between(4, 9)]

ratings["target"] = (ratings["task_rating"] >= 7).astype(int)

if ratings["subject"].duplicated().any():
    raise ValueError("Duplicate participant IDs in ratings")

target_map = ratings.set_index("subject")["target"].to_dict()

def load_data(filename):
    df = pd.read_csv(PROJECT / filename)
    df = df[df["condition"] == "hi"].copy()
    df = df[df["subject"].isin(target_map)].copy()
    df["target"] = df["subject"].map(target_map).astype(int)

    feature_cols = [
        c for c in df.columns
        if c not in ["subject", "condition", "window", "target"]
    ]

    return df, feature_cols

datasets = {
    "Original": "eeg_features.csv",
    "Filtered": "eeg_features_filtered.csv",
}

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=10000,
            class_weight="balanced",
            random_state=42,
        ),
    ),
    "SVM RBF": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced"),
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}

cv = GroupKFold(n_splits=5)
results = []

for dataset_name, filename in datasets.items():
    df, feature_cols = load_data(filename)

    X = df[feature_cols]
    y = df["target"].to_numpy()
    groups = df["subject"].to_numpy()

    print(
        f"\n{dataset_name}: {df['subject'].nunique()} participants, "
        f"{len(df)} windows, {len(feature_cols)} features"
    )

    for model_name, model in models.items():
        participant_rows = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups), start=1
        ):
            model.fit(X.iloc[train_idx], y[train_idx])
            pred = model.predict(X.iloc[test_idx])

            fold_df = pd.DataFrame({
                "subject": groups[test_idx],
                "true": y[test_idx],
                "pred": pred,
            })

            for subject, part in fold_df.groupby("subject"):
                participant_rows.append({
                    "subject": int(subject),
                    "true": int(part["true"].iloc[0]),
                    "pred": int(part["pred"].mode().iloc[0]),
                })

        p = pd.DataFrame(participant_rows)
        acc = accuracy_score(p["true"], p["pred"])
        bacc = balanced_accuracy_score(p["true"], p["pred"])
        f1 = f1_score(p["true"], p["pred"], zero_division=0)

        results.append({
            "dataset": dataset_name,
            "model": model_name,
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "f1_high": f1,
        })

        print(
            f"{model_name:22s} | "
            f"Accuracy={acc:.3f} | "
            f"Balanced accuracy={bacc:.3f} | "
            f"F1={f1:.3f}"
        )

out = pd.DataFrame(results)
out.to_csv(PROJECT / "scaled_comparison_results.csv", index=False)

print("\nSaved:", PROJECT / "scaled_comparison_results.csv")

