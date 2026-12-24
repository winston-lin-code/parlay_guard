"""Train and load a frozen replacement for the tennis first-break experiment."""

import argparse
import csv
from itertools import groupby
import json
import math
from pathlib import Path


SURFACES = ("hard", "clay", "grass")
FEATURES = ("set3_game_margin", "live_serve_won", "opponent_serve_won",
            "hard", "clay", "grass")


def features(surface, games, served, won, selected):
    if surface not in SURFACES or min(served) < 1:
        raise ValueError("Surface or service-point coverage missing")
    other = 1 - selected
    return [games[selected] - games[other], (won[selected] + 4) / (served[selected] + 6),
            (won[other] + 4) / (served[other] + 6), *(int(surface == s) for s in SURFACES)]


def load(path):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if (artifact.get("version") != 1 or artifact.get("features") != list(FEATURES)
            or len(artifact["weights"]) != len(FEATURES)
            or not all(math.isfinite(float(x)) for x in [artifact["intercept"], *artifact["weights"]])):
        raise ValueError("Invalid replacement model artifact")
    return artifact


def predict(artifact, values):
    if len(values) != len(artifact["features"]) or not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Incomplete replacement model features")
    score = artifact["intercept"] + sum(a*b for a,b in zip(artifact["weights"], values))
    return 1 / (1 + math.exp(-max(-700, min(700, score))))


def charted_sample(points, surface, *, include_selected=False):
    set_points = [(key, list(rows)) for key, rows in groupby(
        points, lambda row: (int(row["Set1"]), int(row["Set2"])))]
    if len(set_points) != 3 or set_points[-1][0] != (1, 1):
        return None
    served, won = [0, 0], [0, 0]
    checkpoint = None
    for sets_won, rows in set_points:
        games = [0, 0]
        for before, game in groupby(rows, lambda row: (int(row["Gm1"]), int(row["Gm2"]))):
            game = list(game)
            if tuple(games) != before:
                return None
            winner = int(game[-1]["PtWinner"]) - 1
            if winner not in (0, 1):
                return None
            if games != [6, 6]:
                server = int(game[0]["Svr"]) - 1
                winners = [int(row["PtWinner"]) - 1 for row in game]
                winning_points = winners.count(winner)
                margin = winning_points - winners.count(1-winner)
                if (server not in (0, 1) or any(int(row["Svr"]) - 1 != server for row in game)
                        or any(i not in (0, 1) for i in winners)
                        or winning_points < 4 or margin < 2 or (winning_points > 4 and margin != 2)):
                    return None
                served[server] += len(game)
                won[server] += winners.count(server)
                after = games.copy()
                after[winner] += 1
                if sets_won == (1, 1) and checkpoint is None and server != winner:
                    checkpoint = features(surface, after, served, won, winner), winner
            games[winner] += 1
        if tuple(sorted(games, reverse=True)) not in {(6,i) for i in range(5)} | {(7,5),(7,6)}:
            return None
    if checkpoint:
        x, selected = checkpoint
        outcome = int(games[selected] > games[1-selected])
        return (x, outcome, selected) if include_selected else (x, outcome)
    return None


def train(folder, output):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss

    with (folder / "charting-m-matches.csv").open(encoding="utf-8-sig", errors="replace", newline="") as file:
        metadata = {row["match_id"]: row for row in csv.DictReader(file)}
    samples = {}
    for filename in ("charting-m-points-2010s.csv", "charting-m-points-2020s.csv"):
        with (folder / filename).open(encoding="utf-8-sig", errors="replace", newline="") as file:
            for match_id, rows in groupby(csv.DictReader(file), lambda row: row["match_id"]):
                meta = metadata.get(match_id, {})
                surface = (meta.get("Surface") or "").casefold()
                if meta.get("Best of") != "3" or surface not in SURFACES or not meta["Date"].isdigit():
                    continue
                year = int(meta["Date"][:4])
                if not 2016 <= year <= 2025:
                    continue
                try:
                    sample = charted_sample(list(rows), surface)
                except (TypeError, ValueError):
                    continue
                if sample:
                    samples[match_id] = (year, *sample)
    train, calibration, holdout = ([row[1:] for row in samples.values() if lo <= row[0] <= hi]
                                   for lo,hi in ((2016,2020),(2021,2022),(2023,2025)))
    x, y = zip(*train)
    model = LogisticRegression().fit(x, y)
    x_cal, y_cal = zip(*calibration)
    calibrator = LogisticRegression().fit(model.decision_function(x_cal).reshape(-1, 1), y_cal)
    scale = float(calibrator.coef_[0][0])
    artifact = dict(version=1, features=list(FEATURES), weights=(scale * model.coef_[0]).tolist(),
                    intercept=float(scale * model.intercept_[0] + calibrator.intercept_[0]),
                    trained_years=[2016,2020], calibrated_years=[2021,2022], holdout_years=[2023,2025],
                    training_size=len(train), calibration_size=len(calibration), holdout_size=len(holdout))
    x_test, y_test = zip(*holdout)
    probabilities = [predict(artifact, values) for values in x_test]
    selected = [actual for p,actual in zip(probabilities,y_test) if p >= .7]
    baseline = [sum(y_cal)/len(y_cal)] * len(y_test)
    artifact.update(brier=brier_score_loss(y_test,probabilities), log_loss=log_loss(y_test,probabilities),
                    constant_baseline_brier=brier_score_loss(y_test,baseline),
                    threshold_sample=len(selected), threshold_win_rate=sum(selected)/len(selected) if selected else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(args.source,args.output), indent=2))
