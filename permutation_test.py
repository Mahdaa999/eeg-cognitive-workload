from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

project_dir = Path.home() / "Documents" / "EEG_Project"
base_dir = Path.home() / "Documents" / "STEW"

features = pd.read_csv(project_dir / "eeg_features.csv")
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
    c for c in df.columns
    if c.endswith(("_theta", "_alpha", "_beta"))
]

X = df[feature_cols].reset_index(drop=True)
groups = df["subject"].reset_index(drop=True)

# One true label per participant
participant_labels = (
    df.groupby("subject")["target"].first().sort_index()
)
subjects = participant_labels.index.to_numpy()
true_labels = participant_labels.to_numpy()

cv = GroupKFold(n_splits=5)

def evaluate(labels_by_subject):
    y = groups.map(labels_by_subject).astype(int)

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
       LogisticRegression(max_iter=2000)
    )

    window_predictions = cross_val_predict(
        model, X, y, groups=groups, cv=cv, n_jobs=1
    )

    participant_data = pd.DataFrame({
        "subject": groups,
        "true": y,
        "predicted_window": window_predictions
    })

    participant_data = participant_data.groupby("subject").agg(
        true=("true", "first"),
        predicted=(
            "predicted_window",
            lambda s: int(s.mean() >= 0.5)
        )
    )

    return balanced_accuracy_score(
        participant_data["true"],
        participant_data["predicted"]
    )

true_map = dict(zip(subjects, true_labels))
observed_score = evaluate(true_map)

print("Observed balanced accuracy:", round(observed_score, 4))
n_permutations = 1000
print(f"Running {n_permutations} participant-level permutations...")

rng = np.random.default_rng(42)
permuted_scores = []

for i in range(n_permutations):
    shuffled_labels = rng.permutation(true_labels)
    shuffled_map = dict(zip(subjects, shuffled_labels))

    score = evaluate(shuffled_map)
    permuted_scores.append(score)

    if (i + 1) % 25 == 0:
        print(f"Completed {i + 1}/{n_permutations}")

permuted_scores = np.array(permuted_scores)

p_value = (
    1 + np.sum(permuted_scores >= observed_score)
) / (n_permutations + 1)

exceedances = np.sum(permuted_scores >= observed_score)
print("Permutations >= observed score:", exceedances)

print("\n=== Permutation test results ===")
print("Observed balanced accuracy:", round(observed_score, 4))
print("Mean shuffled balanced accuracy:", round(
    permuted_scores.mean(), 4
))
print("95th percentile shuffled score:", round(
    np.percentile(permuted_scores, 95), 4
))
print("Approximate permutation p-value:", round(p_value, 4))

output_path = project_dir / "permutation_scores.csv"
pd.DataFrame({
    "permuted_balanced_accuracy": permuted_scores
}).to_csv(output_path, index=False)

print("Saved permutation scores to:", output_path)
