from pathlib import Path
import pandas as pd

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

project_dir = Path.home() / "Documents" / "EEG_Project"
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

ratings["subject"] = pd.to_numeric(ratings["subject"], errors="coerce")
ratings["task_rating"] = pd.to_numeric(
    ratings["task_rating"], errors="coerce"
)
ratings = ratings.dropna(subset=["subject", "task_rating"])
ratings["subject"] = ratings["subject"].astype(int)

models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")
    ),
    "SVM (RBF)": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced")
    ),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
}

cv = GroupKFold(n_splits=5)
all_results = []

for version in ["v1", "v2"]:
    file_path = project_dir / (
        "eeg_features.csv" if version == "v1"
        else "eeg_features_v2.csv"
    )

    features = pd.read_csv(file_path)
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
    y = df["target"]
    groups = df["subject"]

    for name, model in models.items():
        predictions = cross_val_predict(
            model, X, y, groups=groups, cv=cv, n_jobs=-1
        )

        evaluation = pd.DataFrame({
            "subject": groups.to_numpy(),
            "true": y.to_numpy(),
            "predicted": predictions
        })

        participants = evaluation.groupby("subject").agg(
            true=("true", "first"),
            predicted=("predicted", lambda s: int(s.mean() >= 0.5))
        )

        all_results.append({
            "version": version,
            "model": name,
            "participants": len(participants),
            "accuracy": accuracy_score(
                participants["true"], participants["predicted"]
            ),
            "balanced_accuracy": balanced_accuracy_score(
                participants["true"], participants["predicted"]
            ),
            "f1": f1_score(
                participants["true"], participants["predicted"],
                zero_division=0
            )
        })

results = pd.DataFrame(all_results)
output_path = project_dir / "fair_feature_comparison.csv"
results.to_csv(output_path, index=False)

print("\n=== Fair comparison: same model settings ===")
print(results.round(3).to_string(index=False))
print("\nSaved to:", output_path)
