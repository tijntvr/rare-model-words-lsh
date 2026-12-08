"""Classifier: brand rule followed by logistic regression including a cross-validated threshold.

We train only once per boostrap (after brand rule)
with class weighting (higher weights for duplicates), independent of the LSH configuration. The
threshold aims to maximize F1 on 5-fold out-of-fold probabilities (stratified folds over
pairs). then the final model fitted on all training pairs. The rarity threshold
y of the identifiers (features.py) is chosen from CLASSIFIER_Y_GRID with the same
cross-validation. Model, treshold and y stay fixed for every configuration and
(b, r) of the bootstrap.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from src.config import CLASSIFIER_Y_GRID
from src.features import feature_matrix, product_info
from src.preprocessing import brands_conflict

N_FOLDS = 5


def cross_shop_pairs(ids: list[int], shops: pd.Series) -> list[tuple[int, int]]:
    """All pairs (i < j) within `ids` for which products do not come from the same shop"""
    pairs = []
    for i, j in combinations(sorted(ids), 2):
        if shops[i] != shops[j]:
            pairs.append((i, j))
    return pairs


def apply_brand_rule(pairs: list[tuple[int, int]], clean: pd.DataFrame) -> list[tuple[int, int]]:
    """Drop pairs where brand is not the same (as in MSMP+ they are never duplicates)."""
    brands = clean["brand"]
    return [(i, j) for i, j in pairs if not brands_conflict(brands[i], brands[j])]


def pair_labels(pairs: list[tuple[int, int]], true_pairs: set[tuple[int, int]]) -> np.ndarray:
    """1 for a 'ground-truth' duplicate pair, else 0."""
    return np.array([int(pair in true_pairs) for pair in pairs])


def make_model() -> LogisticRegression:
    """Logistic regression with class weighting."""
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def out_of_fold_probabilities(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Probability of each pair from a model that didn't see that particular pair (5 folds).

    Stratified K Fold across pairs so that every fold gets about 1/5 of the duplicates.
    """
    probabilities = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fit_rows, held_out_rows in folds.split(X, y):
        model = make_model().fit(X[fit_rows], y[fit_rows])
        probabilities[held_out_rows] = model.predict_proba(X[held_out_rows])[:, 1]
    return probabilities


def best_threshold(probabilities: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Threshold with the highest F1 (used to compare probability of duplicate to).

    We drop the lastt value of precision recall since it returns one value more than threshol
    (last point is 1,0 (no threshold)).
    Thresholds are increasing, we take the first max so lowest threshold if tied on F1.
    """
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def train_matcher(
    clean: pd.DataFrame,
    info: dict[int, dict],
    train_ids: list[int],
    true_pairs: set[tuple[int, int]],
    seed: int,
) -> dict:
    """Fitting the matcher on the training set of a bootstr

    Only training pairs receive a labels. Returns the final model with the threshold and the
    out-of-fold F1 at threshold.
    """
    pairs = apply_brand_rule(cross_shop_pairs(train_ids, clean["shop"]), clean)
    X = feature_matrix(info, pairs)
    y = pair_labels(pairs, true_pairs)

    oof = out_of_fold_probabilities(X, y, seed)
    threshold, cv_f1 = best_threshold(oof, y)
    model = make_model().fit(X, y)
    return {"model": model, "threshold": threshold, "cv_f1": cv_f1}


def choose_y(cv_f1_by_y: dict[float, float]) -> float:
    """The y with the highest out-of-fold F1 is selected"""
    best_y, best_f1 = None, -1.0
    for y in sorted(cv_f1_by_y):
        if cv_f1_by_y[y] > best_f1:  # strictly higher hence the smaller y wins a tie
            best_y, best_f1 = y, cv_f1_by_y[y]
    return best_y


def tune_matcher(
    clean: pd.DataFrame,
    train_ids: list[int],
    true_pairs: set[tuple[int, int]],
    seed: int,
    y_grid: list[float] = CLASSIFIER_Y_GRID,
) -> tuple[dict, dict[int, dict], float, dict[float, float]]:
    """Train the mathcer one time per y (from y_grid) on training and keep highest CV F1

    Returns (matcher, product info, chosen y, out-of-fold F1 per y).
    """
    results = {}
    for y in y_grid:
        info = product_info(clean, train_ids, y=y)
        results[y] = (train_matcher(clean, info, train_ids, true_pairs, seed), info)
    cv_f1_by_y = {y: results[y][0]["cv_f1"] for y in y_grid}
    chosen = choose_y(cv_f1_by_y)
    matcher, info = results[chosen]
    return matcher, info, chosen, cv_f1_by_y


def score_pairs(
    matcher: dict, clean: pd.DataFrame, info: dict[int, dict], pairs: list[tuple[int, int]]
) -> dict[tuple[int, int], float]:
    """ probability of being a duplicate for every pair that passes the brand rule."""
    kept = apply_brand_rule(sorted(pairs), clean)
    if not kept:
        return {}
    probabilities = matcher["model"].predict_proba(feature_matrix(info, kept))[:, 1]
    return dict(zip(kept, probabilities.tolist()))


def predicted_duplicates(
    scores: dict[tuple[int, int], float], threshold: float
) -> dict[tuple[int, int], float]:
    """pairs with probability >= threshold (transitivity not solved here yet)."""
    return {pair: p for pair, p in scores.items() if p >= threshold}
