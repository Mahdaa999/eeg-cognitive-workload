from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

project_dir = Path.home() / "Documents" / "EEG_Project"
base_dir = Path.home() / "Documents" / "STEW"

features = pd.read_csv(project_dir / "eeg_features_v2.csv")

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

df = features[features["condition"] == "hi"].merge(
    ratings[["subject", "task_rating"]],
    on="subject",
    how="inner"
)

df = df[df["task_rating"].between(4, 9)].copy()
df["target"] = (df["task_rating"] >= 7).astype(int)

feature_cols = [
    col for col in df.columns
    if col.endswith(("_theta", "_alpha", "_beta"))
]

X = df[feature_cols]
y = df["target"]
groups = df["subject"]

cv = GroupKFold(n_splits=5)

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

results = []

for name, model in models.items():
    print(f"\nEvaluating {name}...")

    window_predictions = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        n_jobs=-1
    )

    evaluation = pd.DataFrame({
        "subject": groups.to_numpy(),
        "true": y.to_numpy(),
        "predicted": window_predictions
    })

    participant_results = evaluation.groupby("subject").agg(
        true=("true", "first"),
        predicted=("predicted", lambda s: int(s.mean() >= 0.5))
    )

    true = participant_results["true"]
    pred = participant_results["predicted"]

    accuracy = accuracy_score(true, pred)
    balanced = balanced_accuracy_score(true, pred)
    f1 = f1_score(true, pred, zero_division=0)

    print("Participants:", len(participant_results))
    print("Accuracy:", round(accuracy, 3))
    print("Balanced accuracy:", round(balanced, 3))
    print("F1:", round(f1, 3))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(true, pred, labels=[0, 1]))

    results.append({
        "model": name,
        "participants": len(participant_results),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "f1": f1
    })

results_df = pd.DataFrame(results)
output_path = project_dir / "workload_results_v2.csv"
results_df.to_csv(output_path, index=False)

print("\n=== Comparison of improved features ===")
print(results_df.round(3).to_string(index=False))
print("\nSaved to:", output_path)
