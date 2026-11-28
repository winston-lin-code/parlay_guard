
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.wcbb_feature_experiments import (
    intervals,
    FIXED_TIMES,
)

root = Path("results/wcbb-feature-experiments")

files = list(root.rglob("out_of_fold_predictions.csv.gz"))

if not files:
    raise FileNotFoundError("No saved predictions found.")

source = max(files, key=lambda p: p.stat().st_mtime)

print(f"Loading: {source}")

predictions = pd.read_csv(source)

fixed = predictions[
    predictions["seconds_remaining"].isin(FIXED_TIMES)
].copy().reset_index(drop=True)

metadata = {
    "game_id",
    "season",
    "seconds_remaining",
    "home_win",
}

names = [
    col for col in predictions.columns
    if col not in metadata
]

print(f"Unique games: {fixed.game_id.nunique():,}")
print(f"Snapshots: {len(fixed):,}")
print(f"Models: {len(names)}")

assert not fixed.duplicated(
    ["season", "game_id", "seconds_remaining"]
).any()

assert fixed.groupby(
    ["season", "game_id"]
).size().eq(len(FIXED_TIMES)).all()

print("Recalculating paired bootstrap...")

with threadpool_limits(limits=2):
    results = intervals(fixed, names, 1000)

expected_games = fixed["game_id"].nunique()

assert results["games"].eq(expected_games).all(), (
    "Bootstrap still has incorrect game counts."
)

destination = source.parent / "paired_game_bootstrap_corrected.csv"

results.to_csv(destination, index=False)

selected = results[
    (results["candidate"] == "logistic__combined_plus_all")
    & (results["reference"] == "logistic__combined")
]

print("\nCORRECTED BOOTSTRAP RESULTS")
print(selected.to_string(index=False))

print(f"\nSaved to: {destination}")
