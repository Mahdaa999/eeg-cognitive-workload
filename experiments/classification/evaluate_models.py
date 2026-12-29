
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Load extracted EEG features
project_dir = Path.home() / "Documents" / "EEG_Project"
data_path = project_dir / "eeg_features.csv"

df = pd.read_csv(data_path)

# Use recording condition as the target:
# lo = 0, hi = 1
y = (df["condition"] == "hi").astype(int)

# Only spectral features are predictors.
# Subject and window IDs must not be used as features.
feature_cols = [
    col for col in df.columns
    if col.endswith(("_theta", "_alpha", "_beta"))
]

X = df[feature_cols]
groups = df["subject"]

print("Dataset shape:", X.shape)
print("Unique subjects:", groups.nunique())
print("Class counts:")
print(y.value_counts().rename(index={0: "lo", 1: "hi"}))

# Each subject appears in only one test fold.
cv = GroupKFold(n_splits=5)

models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),
    "SVM (RBF)": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(kernel="rbf")
    ),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    )
}

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1"
}

results = []

for name, model in models.items():
    print(f"\nEvaluating {name}...")

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    row = {"Model": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()

    results.append(row)

results_df = pd.DataFrame(results)

for metric in scoring:
    results_df[f"{metric}_result"] = results_df.apply(
        lambda r: (
            f"{r[f'{metric}_mean']:.3f} "
            f"+/- {r[f'{metric}_std']:.3f}"
        ),
        axis=1
    )

print("\n=== Cross-subject evaluation results ===")
print(
    results_df[
        ["Model", "accuracy_result",
         "balanced_accuracy_result", "f1_result"]
    ].to_string(index=False)
)

output_path = project_dir / "model_results.csv"
results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

