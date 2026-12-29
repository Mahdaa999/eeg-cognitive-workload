
from pathlib import Path
import pandas as pd

base_dir = Path.home() / "Documents" / "STEW"

rating_files = list(base_dir.rglob("ratings.txt"))
if not rating_files:
    raise FileNotFoundError("ratings.txt was not found")

ratings_path = rating_files[0]

ratings = pd.read_csv(
    ratings_path,
    header=None,
    names=["subject", "rest_rating", "task_rating"],
    skipinitialspace=True
)

ratings = ratings.apply(pd.to_numeric, errors="coerce")
ratings = ratings.dropna()

print("Ratings file:", ratings_path)
print("Subjects with available ratings:", len(ratings))

print("\nRest rating distribution:")
print(ratings["rest_rating"].value_counts().sort_index())

print("\nTask rating distribution:")
print(ratings["task_rating"].value_counts().sort_index())

def categorize(rating):
    if rating <= 3:
        return "low"
    elif rating <= 6:
        return "medium"
    return "high"

for column, label in [
    ("rest_rating", "Rest"),
    ("task_rating", "Task")
]:
    print(f"\n{label} workload categories:")
    print(
        ratings[column]
        .apply(categorize)
        .value_counts()
        .reindex(["low", "medium", "high"], fill_value=0)
    )

